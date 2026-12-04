"""Test a short, motion-gated exception to the green-background rule."""
import argparse
from collections import deque
import math
import time

from . import run_local_search_001 as local
from . import run_targeted_004 as trial
from .run_grass_filter_001 import appearance
from vision.ball_tracking import BallTrack, center, outside_people

bench = local.bench
pilot = bench.pilot
cv2 = bench.cv2
OUT = pilot.WORK / "off_grass_continuation_001"
MODES = ("strict", "guarded")
MIN_CONFIDENCE = .10
MIN_SPEED = 4
MAX_AGE = 8
MAX_GAP = 2
BASE_RADIUS = 18
GAP_RADIUS = 4


class Continuation:
    """Allow only measured detections near a recent, moving track."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.positions = deque(maxlen=2)
        self.last_on_grass = None

    def candidates(self, frame, ground, off_grass):
        if len(self.positions) < 2 or self.last_on_grass is None or frame - self.last_on_grass > MAX_AGE:
            return []
        (earlier_frame, earlier), (previous_frame, previous) = self.positions
        gap = frame - previous_frame
        if gap > MAX_GAP or previous_frame != earlier_frame + 1:
            return []
        vx, vy = previous[0] - earlier[0], previous[1] - earlier[1]
        if math.hypot(vx, vy) < MIN_SPEED:
            return []
        prediction = previous[0] + gap * vx, previous[1] + gap * vy
        radius = BASE_RADIUS + GAP_RADIUS * (gap - 1)
        if any(row["confidence"] >= MIN_CONFIDENCE
               and math.dist(center(row["bbox"]), prediction) <= radius for row in ground):
            return []
        return [row for row in off_grass if row["confidence"] >= MIN_CONFIDENCE
                and math.dist(center(row["bbox"]), prediction) <= radius]

    def observe(self, frame, observation, ground):
        if observation["state"] == "observed":
            self.positions.append((frame, (observation["x"], observation["y"])))
            if any(observation["bbox"] is item["bbox"] for item in ground):
                self.last_on_grass = frame


def evaluate(root, clip, people_model, ball_model, expected):
    trackers = {name: BallTrack() for name in MODES}
    rows = {name: [] for name in MODES}
    continuation = Continuation()
    cuts = []
    history = None
    for index, frame in enumerate(clip["frames"]):
        number = frame["source_frame"]
        image = cv2.imread(str(root / frame["image"]))
        if image is None or image.shape[:2] != (clip["height"], clip["width"]):
            raise ValueError(f"Bad frame: {number}")
        if index == 0:
            for _ in range(5):
                bench.detect(people_model, image, 0, 1280, .2)
                bench.detect(ball_model, image, 0, 960, .05)
        started = time.perf_counter()
        thumb = cv2.cvtColor(cv2.resize(image, (160, 90)), cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([thumb], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(histogram, histogram)
        if history is not None and cv2.compareHist(history, histogram, cv2.HISTCMP_BHATTACHARYYA) > .65:
            for tracker in trackers.values():
                tracker.reset()
            continuation.reset()
            cuts.append(number)
        history = histogram
        scene_ms = (time.perf_counter() - started) * 1000
        people, people_ms = bench.elapsed_call(lambda: bench.detect(people_model, image, 0, 1280, .2))
        raw, ball_ms = bench.elapsed_call(lambda: bench.detect(ball_model, image, 0, 960, .05))
        started = time.perf_counter()
        boxes = [box for box, _ in people]
        ground, off_grass = [], []
        for box, confidence in raw:
            if not outside_people(box, boxes):
                continue
            shape, white, grass = appearance(image, box)
            if shape and white >= .20:
                group = ground if grass >= .35 else off_grass
                group.append({"bbox": box, "confidence": confidence})
        ball_ms += (time.perf_counter() - started) * 1000

        truth = bench.ground_truth(frame)
        top = max(raw, key=lambda item: item[1], default=None)
        for mode in MODES:
            started = time.perf_counter()
            extra = continuation.candidates(number, ground, off_grass) if mode == "guarded" else []
            observation = trackers[mode].update(number, ground + extra, global_search=True)
            if mode == "guarded":
                continuation.observe(number, observation, ground)
            stage_ms = ball_ms + (time.perf_counter() - started) * 1000
            row = local.frame_row(observation, frame, truth, top, stage_ms, people_ms, scene_ms)
            row["admitted_off_grass"] = len(extra)
            row["emitted_off_grass"] = any(observation["bbox"] is item["bbox"] for item in extra)
            rows[mode].append(row)

    if local.signature(rows["strict"]) != local.signature(expected):
        raise ValueError(f"Frozen baseline changed: {clip['sequence']}")
    return {"details": rows, "scene_cuts": cuts}


def score(clips):
    output = {}
    for mode in MODES:
        rows = [row for clip in clips for row in clip["details"][mode]]
        stats = bench.summarize(rows)
        timings = [row["scene_ms"] + row["people_ms"] + row["ball_ms"] for row in rows]
        clip_stats = [bench.summarize(clip["details"][mode]) for clip in clips]
        stats.update(
            longest_correct_run_frames=max(clip["longest_correct_run_frames"] for clip in clip_stats),
            correct_segments=sum(clip["correct_segments"] for clip in clip_stats),
            p95_vision_ms=round(float(bench.np.percentile(timings, 95)), 2),
            frames_within_40_ms=sum(ms <= 40 for ms in timings),
            frames_with_admitted_off_grass=sum(bool(row["admitted_off_grass"]) for row in rows),
            frames_with_emitted_off_grass=sum(row["emitted_off_grass"] for row in rows),
        )
        output[mode] = stats
    return output


def main():
    pilot.choose_device()
    baseline, weights, _, _ = trial.checkpoint_configs()[0]
    audit = pilot.read_json(local.OUT / "report.json")
    if pilot.digest(weights) != audit["protocol"]["checkpoint_sha256"]:
        raise ValueError("Baseline checkpoint changed")
    sources = [(name, local.WORK / name, batch, "full_frame")
               for name, batch in audit["batches"].items()]
    reference = pilot.read_json(trial.RUN / "holdout_comparison" / "report.json")
    sources.append(("reviewed_match", trial.RUN / "holdout_input", reference, baseline))
    people = pilot.YOLO(str(pilot.BASELINE))
    ball = pilot.YOLO(str(weights))
    report = {"protocol": {
        "checkpoint_sha256": pilot.digest(weights), "max_frames_since_on_grass": MAX_AGE,
        "max_gap_frames": MAX_GAP, "min_confidence": MIN_CONFIDENCE, "min_speed_px_per_frame": MIN_SPEED,
        "base_prediction_radius_px": BASE_RADIUS, "extra_radius_per_gap_frame_px": GAP_RADIUS,
        "policy": "Retain size, white-color and person gates. Only use a compatible actual detection "
                  "near a recent consecutive track with on-grass history. Prefer a strong matching on-grass candidate.",
        "scope": "Previously reviewed footage. Reference positions used only for scoring.",
        "timing_scope": "Scene check, both detectors, shared appearance features and tracking. Excludes file I/O.",
    }, "batches": {}}
    groups = {"historical_clips": [], "reviewed_match": []}
    for name, root, prior, key in sources:
        fingerprints = prior.get("protocol", prior)
        for file, field in (("source_manifest.json", "source_sha256"), ("negative_review.json", "review_sha256")):
            if pilot.digest(root / file) != fingerprints[field]:
                raise ValueError(f"Frozen evaluation changed: {name}/{file}")
        clips = {}
        for clip in local.load_data(root)["clips"]:
            if clip["fps"] != 25:
                raise ValueError("Unexpected frame rate")
            sequence = clip["sequence"]
            result = evaluate(root, clip, people, ball, prior["clips"][sequence]["details"][key])
            result["metrics"] = score([result])
            clips[sequence] = result
            groups["reviewed_match" if name == "reviewed_match" else "historical_clips"].append(result)
            print(sequence, {mode: (stats["correct"], stats["wrong"], stats["false_marks"],
                                   stats["frames_with_emitted_off_grass"])
                             for mode, stats in result["metrics"].items()}, flush=True)
        report["batches"][name] = {"source_sha256": fingerprints["source_sha256"],
                                   "review_sha256": fingerprints["review_sha256"], "clips": clips}
    report["summary"] = {name: score(clips) for name, clips in groups.items()}
    OUT.mkdir(exist_ok=True)
    pilot.write_json(OUT / "report.json", report)
    for group, metrics in report["summary"].items():
        print(group, metrics, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
