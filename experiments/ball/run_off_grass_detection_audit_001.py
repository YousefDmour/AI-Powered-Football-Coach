"""Audit ball detection before tracking, grouped by background and ball size."""
import argparse
import math
from collections import defaultdict

from . import run_off_grass_continuation_001 as replay
from vision.ball_tracking import center

bench, pilot, cv2 = replay.bench, replay.pilot, replay.cv2
OUT = pilot.WORK / "off_grass_detection_audit_001"


def background_ratio(image, box):
    x, y = map(int, center(box))
    side = max(box[2] - box[0], box[3] - box[1])
    radius = max(14, int(2 * side))
    h, w = image.shape[:2]
    window = image[max(0, y-radius):min(h, y+radius), max(0, x-radius):min(w, x+radius)]
    hsv = cv2.cvtColor(window, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (35, 45, 35), (90, 255, 255)).mean() / 255


def summarize(rows):
    return {
        "visible_frames": len(rows),
        "nearby_detection": sum(row["nearby_detection"] for row in rows),
        "top_detection_correct": sum(row["top_detection_correct"] for row in rows),
        "tracker_correct": sum(row["tracker_correct"] for row in rows),
        "tracker_wrong": sum(row["tracker_wrong"] for row in rows),
        "tracker_no_mark": sum(row["tracker_no_mark"] for row in rows),
    }


def audit_clip(root, clip, expected, model, cls, size):
    rows = []
    for frame, prior in zip(clip["frames"], expected, strict=True):
        number = frame["source_frame"]
        if prior["source_frame"] != number or prior["visibility"] != frame["visibility"]:
            raise ValueError(f"Frozen replay timeline differs at {number}")
        truth = bench.ground_truth(frame)
        if truth is None:
            continue
        image = cv2.imread(str(root / frame["image"]))
        if image is None or image.shape[:2] != (clip["height"], clip["width"]):
            raise ValueError(f"Bad image at {number}")
        raw = bench.detect(model, image, cls, size, .05)
        top = max(raw, key=lambda item: item[1], default=None)
        distances = [math.dist(center(box), truth) for box, _ in raw]
        top_error = math.dist(center(top[0]), truth) if top else None
        if (top is not None and top[0] != prior["raw_box"]) or (top is None and prior["raw_box"] is not None):
            raise ValueError(f"Raw detector does not match the baseline at {number}")
        box = frame["bbox"]
        error = prior["error_px"]
        grass = background_ratio(image, box)
        rows.append({
            "source_frame": number, "sequence": clip["sequence"], "image": frame["image"], "bbox": box,
            "background": "low_grass" if grass < .35 else "green",
            "green_fraction": round(grass, 4), "long_side_px": max(box[2]-box[0], box[3]-box[1]),
            "nearby_detection": min(distances, default=math.inf) <= 20,
            "top_detection_correct": top_error is not None and top_error <= 20,
            "tracker_correct": error is not None and error <= 20,
            "tracker_wrong": error is not None and error > 20,
            "tracker_no_mark": prior["state"] != "observed",
        })
    return rows


def build_sheet(sources, groups):
    tiles = []
    for sequence, rows in groups.items():
        misses = [row for row in rows if row["background"] == "low_grass" and not row["nearby_detection"]]
        for index in sorted({len(misses)//4, len(misses)*3//4}) if misses else ():
            row = misses[index]
            image = cv2.imread(str(sources[sequence] / row["image"]))
            x, y = map(int, center(row["bbox"]))
            height, width = image.shape[:2]
            left, top = min(max(x-145, 0), width-290), min(max(y-75, 0), height-150)
            tile = image[top:top+150, left:left+290].copy()
            x1, y1, x2, y2 = map(int, row["bbox"])
            cv2.rectangle(tile,(x1-left,y1-top),(x2-left,y2-top),(60,230,80),1)
            tile = cv2.copyMakeBorder(tile,25,0,0,0,cv2.BORDER_CONSTANT,value=(20,24,22))
            caption = f"{sequence} / frame {row['source_frame']}"
            cv2.putText(tile,caption,(5,17),0,.49,(255,255,255),1,cv2.LINE_AA)
            tiles.append(tile)
    if tiles:
        tiles += [bench.np.zeros_like(tiles[0])]*(-len(tiles)%3)
        sheet = bench.np.vstack([bench.np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)])
        if not cv2.imwrite(str(OUT/"low_grass_misses.jpg"),sheet):
            raise OSError("Could not save diagnostic sheet")


def run():
    pilot.choose_device()
    old = pilot.read_json(replay.OUT/"report.json")
    _, weights, cls, size = replay.trial.checkpoint_configs()[0]
    if pilot.digest(weights) != old["protocol"]["checkpoint_sha256"]:
        raise ValueError("Detector weights changed")
    model = pilot.YOLO(str(weights))
    groups, sources = {}, {}
    combined = defaultdict(list)
    for name, batch in old["batches"].items():
        root = replay.trial.RUN/"holdout_input" if name=="reviewed_match" else pilot.WORK/name
        for filename, key in (("source_manifest.json","source_sha256"),("negative_review.json","review_sha256")):
            if pilot.digest(root/filename) != batch[key]:
                raise ValueError(f"Frozen input changed: {name}/{filename}")
        for clip in replay.local.load_data(root)["clips"]:
            seq = clip["sequence"]
            rows = audit_clip(root, clip, batch["clips"][seq]["details"]["strict"], model, cls, size)
            groups[seq], sources[seq] = rows, root
            for row in rows:
                label = row["background"]
                combined[label].append(row)
                combined[label+"_small" if row["long_side_px"] <= 18 else label+"_larger"].append(row)
            print(seq, {key:summarize([row for row in rows if row["background"]==key])
                        for key in ("green","low_grass")}, flush=True)
    summary = {label:summarize(rows) for label,rows in combined.items()}
    OUT.mkdir(exist_ok=True)
    pilot.write_json(OUT/"report.json", {"summary":summary,"clips":groups,
                     "protocol":{"detector_sha256":pilot.digest(weights), "confidence":.05, "center_tolerance_px":20,
                                 "background":"Green fraction around the reviewed box. Low grass means less than 35%; it is not a flight label.",
                                 "small_ball_long_side_px":18}})
    build_sheet(sources,groups)
    print(summary, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
