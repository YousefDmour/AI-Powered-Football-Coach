"""Evaluate an explicitly reviewed aerial-ball set and separate absence controls."""
import argparse
import math

from . import run_targeted_004 as trial
from .run_grass_filter_001 import load_data
from vision.ball_tracking import BallTrack, center, outside_people, valid_ball

bench, pilot = trial.bench, trial.pilot
cv2, np = bench.cv2, bench.np
ROOT = pilot.WORK / "airborne_review_001"
SELECTION = ROOT / "selection.json"


def freeze():
    if SELECTION.exists():
        raise FileExistsError(SELECTION)
    reviewed = {
        "SNMOT-130": [337, 349, 353, 357, 361, 365, 369, 373, 381],
        "SNMOT-195": [421, 425, 426, 427, 429, 432],
    }
    sources = []
    for seq, frames in reviewed.items():
        root = ROOT / seq
        manifest = pilot.read_json(root / "source_manifest.json")
        clip, = manifest["clips"]
        visible = {row["source_frame"] for row in clip["frames"] if row["visibility"] == "visible"}
        if not set(frames) <= visible:
            raise ValueError(f"Missing reference box in {seq}")
        pilot.write_json(root / "negative_review.json", {
            "source_manifest_sha256": pilot.digest(root / "source_manifest.json"),
            "clips": {seq: {"not_visible_frames": []}},
        })
        sources.append(source(root, seq, frames, "aerial_positive"))
    for batch, seq in (("continuous_002", "SNMOT-150"), ("continuous_001", "SNMOT-193")):
        root = pilot.WORK / batch
        review = pilot.read_json(root / "negative_review.json")
        sources.append(source(root, seq, review["clips"][seq]["not_visible_frames"], "absence_control"))
    pilot.write_json(SELECTION, {"method": "Selected aerial frames by visual review before inference. "
        "Retained only clear original provider boxes. Absence labels are from earlier frozen reviews.",
        "sources": sources})


def source(root, sequence, frames, group):
    return {"root": root.relative_to(pilot.WORK).as_posix(), "sequence": sequence,
            "frames": frames, "group": group, "source_sha256": pilot.digest(root / "source_manifest.json"),
            "review_sha256": pilot.digest(root / "negative_review.json")}


def evaluate(clip, spec, root, ball, people_model, cls, size):
    tracker = BallTrack()
    previous = None
    details = []
    selected = set(spec["frames"])
    for frame in clip["frames"]:
        number = frame["source_frame"]
        image = cv2.imread(str(root / frame["image"]))
        if image is None or image.shape[:2] != (clip["height"], clip["width"]):
            raise ValueError(f"Bad image: {number}")
        thumbnail = cv2.cvtColor(cv2.resize(image, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([thumbnail], [0,1], None, [24,16], [0,180,0,256])
        cv2.normalize(hist, hist)
        if previous is not None and cv2.compareHist(previous, hist, cv2.HISTCMP_BHATTACHARYYA) > .65:
            tracker.reset()
        previous = hist
        people = [box for box, _ in bench.detect(people_model, image, 0, 1280, .2)]
        raw = bench.detect(ball, image, cls, size, .05)
        kept = [{"bbox":box, "confidence":conf} for box,conf in raw
                if valid_ball(image,box) and outside_people(box,people)]
        observation = tracker.update(number, kept, global_search=True)
        if number not in selected:
            continue
        truth = bench.ground_truth(frame)
        expected = "visible" if spec["group"] == "aerial_positive" else "not_visible"
        if frame["visibility"] != expected:
            raise ValueError(f"Visibility differs from the frozen selection at {number}")
        best = max(raw, key=lambda item: item[1], default=None)
        nearest = min(raw, key=lambda item: math.dist(center(item[0]),truth), default=None) if truth else None
        observed = (observation["x"], observation["y"]) if observation["state"] == "observed" else None
        details.append({
            "source_frame": number, "image": frame["image"], "reference": truth, "track": observed,
            "top_raw": center(best[0]) if best else None,
            "nearest_raw": center(nearest[0]) if nearest else None,
            "nearby_detection": bool(nearest and math.dist(center(nearest[0]),truth) <= 20),
            "top_correct": bool(best and truth and math.dist(center(best[0]),truth) <= 20),
            "nearby_after_filters": bool(truth and any(math.dist(center(row["bbox"]),truth) <= 20
                                                       for row in kept)),
            "correct_track": bool(truth and observed and math.dist(observed,truth) <= 20),
        })
    if len(details) != len(selected):
        raise ValueError("Incomplete evaluation selection")
    return details


def positive_examples(rows):
    nearby = [row for row in rows if row["nearby_detection"]]
    missed = [row for row in rows if not row["nearby_detection"]]
    return nearby[:1] + missed[::max(len(missed)//3, 1)][:3-len(nearby[:1])]


def preview(examples):
    tiles = []
    for spec, row in examples:
        root = pilot.WORK / spec["root"]
        image = cv2.imread(str(root / row["image"]))
        point = row["reference"] or row["track"] or row["top_raw"]
        if point is None:
            continue
        h,w = image.shape[:2]
        x = min(max(round(point[0])-150,0),w-300)
        y = min(max(round(point[1])-80,0),h-160)
        tile = image[y:y+160,x:x+300].copy()
        for mark, radius, color in ((row["reference"],14,(40,235,80)),
                                    (row["nearest_raw"] if row["reference"] else row["top_raw"],9,(230,220,30)),
                                    (row["track"],5,(0,165,255))):
            if mark is not None:
                cv2.circle(tile,(round(mark[0]-x),round(mark[1]-y)),radius,color,2,cv2.LINE_AA)
        tile = cv2.copyMakeBorder(tile,30,24,0,0,cv2.BORDER_CONSTANT,value=(24,30,30))
        label = f"{spec['sequence']}  |  f{row['source_frame']}"
        cv2.putText(tile,label,(8,20),0,.55,(245,245,245),1,cv2.LINE_AA)
        footer = ("ball absent" if row["reference"] is None else
                  "nearby YOLO candidate" if row["nearby_detection"] else "no nearby YOLO candidate")
        cv2.putText(tile,footer,(8,207),0,.46,(245,245,245),1,cv2.LINE_AA)
        tiles.append(tile)
    tiles += [np.zeros_like(tiles[0])]*(-len(tiles)%3)
    sheet = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)])
    if not cv2.imwrite(str(ROOT/"comparison.jpg"),sheet):
        raise OSError("Could not write preview")


def run():
    pilot.choose_device()
    selection = pilot.read_json(SELECTION)
    _, weights, cls, size = trial.checkpoint_configs()[0]
    model, people = pilot.YOLO(str(weights)), pilot.YOLO(str(pilot.BASELINE))
    results, examples = {}, []
    for spec in selection["sources"]:
        root = pilot.WORK / spec["root"]
        for filename, key in (("source_manifest.json","source_sha256"),("negative_review.json","review_sha256")):
            if pilot.digest(root/filename) != spec[key]:
                raise ValueError(f"Frozen input changed: {root}/{filename}")
        clip = next(clip for clip in load_data(root)["clips"] if clip["sequence"] == spec["sequence"])
        rows = evaluate(clip, spec, root, model, people, cls, size)
        if spec["group"] == "aerial_positive":
            stats = {key:sum(row[key] for row in rows)
                     for key in ("nearby_detection","top_correct","nearby_after_filters","correct_track")}
            examples.extend((spec, row) for row in positive_examples(rows))
        else:
            stats = {"raw_marks":sum(row["top_raw"] is not None for row in rows),
                     "false_track_marks":sum(row["track"] is not None for row in rows)}
            shown = next((row for row in rows if row["track"]),None)
            if shown is None:
                shown = next((row for row in rows if row["top_raw"]),None)
            if shown:
                examples.append((spec,shown))
        results[spec["sequence"]] = {"group":spec["group"], "game":clip["game"],
                                      "frames":len(rows),"metrics":stats,"details":rows}
        print(spec["sequence"], len(rows), stats, flush=True)
    pilot.write_json(ROOT/"report.json", {"selection_sha256":pilot.digest(SELECTION),
                     "detector_sha256":pilot.digest(weights), "center_tolerance_px":20, "clips":results})
    preview(examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","run"))
    {"freeze":freeze,"run":run}[parser.parse_args().stage]()
