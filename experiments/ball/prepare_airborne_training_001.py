"""Prepare a training-only review batch for aerial balls and look-alikes."""
import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
import zipfile

import cv2
import numpy as np

from . import prepare_targeted_001 as prior_batch
from .run_airborne_review_001 import SELECTION as EVALUATION_SELECTION
from .run_off_grass_detection_audit_001 import background_ratio
from .run_targeted_004 import checkpoint_configs
from .soccernet_source import RemoteZip, SIZES, URL_ROOT, load_entry, parse_ini
from . import run_continuous_001 as bench
from vision.ball_tracking import center

BASE = prior_batch.OUT.parent
OUT = BASE / "airborne_training_001"
CLIPS = {"4": (64, 65, 70, 71, 73, 74), "6": (101, 104, 105, 108, 112, 115)}
POSITIVE_LIMIT = 16
GAP_LIMIT = 6


def exclusions():
    excluded = defaultdict(set)
    hashes = set()
    for path in (BASE/"soccernet_multigame_002/manifest.json", prior_batch.OUT/"manifest.json",
                 bench.pilot.WORK/"hard_negatives_001/candidate_manifest.json"):
        for row in bench.read_json(path)["frames"]:
            excluded[row["sequence"]].add(row.get("source_frame", row.get("frame")))
            hashes.add(row["sha256"])
    for spec in bench.read_json(EVALUATION_SELECTION)["sources"]:
        manifest = bench.read_json(bench.pilot.WORK/spec["root"]/"source_manifest.json")
        for clip in manifest["clips"]:
            hashes.update(row["sha256"] for row in clip["frames"])
    return excluded, hashes


def plan(game, seq, entries, excluded):
    prefix = f"train/{seq}"
    meta = parse_ini(load_entry("train", entries[f"{prefix}/gameinfo.ini"]))
    info = parse_ini(load_entry("train", entries[f"{prefix}/seqinfo.ini"]))
    if meta["gameID"] != game:
        raise ValueError(f"Unexpected source match for {seq}")
    width, height, fps, length = (int(info[k]) for k in ("imWidth","imHeight","frameRate","seqLength"))
    ball_ids = {int(key.removeprefix("trackletid_")) for key, value in meta.items()
                if key.startswith("trackletid_") and value.split(";")[0].strip().lower()=="ball"}
    refs = defaultdict(list)
    labels = load_entry("train", entries[f"{prefix}/gt/gt.txt"]).decode("utf-8-sig")
    for number, track, x, y, w, h, *_ in csv.reader(labels.splitlines()):
        if int(track) not in ball_ids:
            continue
        x,y,w,h = map(float,(x,y,w,h))
        box = [max(0,x),max(0,y),min(width,x+w),min(height,y+h)]
        if box[0]<box[2] and box[1]<box[3]:
            refs[int(number)].append(box)
    positions = {n: center(boxes[0]) for n, boxes in refs.items() if len(boxes) == 1}
    speed = {n: math.dist(positions[n-2],positions[n+2])/4 for n in positions
             if n-2 in positions and n+2 in positions}
    chosen = {}

    def select(candidates, kind, count):
        for n in candidates:
            if any(abs(n-k) < 12 for k in chosen) or any(abs(n-k) <= 7 for k in excluded):
                continue
            chosen[n] = kind
            count -= 1
            if count == 0:
                break

    moving = [n for n,s in speed.items() if 3 <= s <= 65]
    select(sorted(moving, key=lambda n: (positions[n][1], n)), "aerial_candidate", 8)
    select(sorted(moving, key=lambda n: (-speed[n], n)), "aerial_candidate", 6)
    gaps = [n for n in range(9,length-7) if all(k not in refs for k in range(n-8,n+9))]
    select(sorted(gaps,key=lambda n: abs(n-length/2)), "lookalike_candidate", 6)
    jobs = []
    for n, kind in sorted(chosen.items()):
        identifier = f"{seq}_{n:06}"
        jobs.append(("train", entries[f"{prefix}/img1/{n:06}.jpg"], {
            "id":identifier, "image":f"images/{identifier}.jpg", "source_frame":n,
            "time_seconds":round((n-1)/fps,3), "width":width, "height":height,
            "source_group":f"soccernet_game_{game}", "sequence":seq, "selection":kind,
            "reference_bbox":refs[n][0] if kind=="aerial_candidate" else None,
        }))
    return jobs


def diverse(rows, limit):
    # Cycle among clips, strongest remaining candidate per clip first.
    by_clip = defaultdict(list)
    for item in sorted(rows, key=lambda item: item[0]):
        by_clip[item[2]["sequence"]].append(item)
    selected = []
    while by_clip and len(selected) < limit:
        for sequence, group in list(by_clip.items()):
            _, data, row = group.pop(0)
            selected.append((data,row))
            if not group:
                del by_clip[sequence]
            if len(selected) == limit:
                break
    return selected


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    previous, old_hashes = exclusions()
    with zipfile.ZipFile(RemoteZip(f"{URL_ROOT}/train.zip",SIZES["train"])) as archive:
        entries = {item.filename:item for item in archive.infolist()}
    clips = [(game, f"SNMOT-{number:03}") for game, numbers in CLIPS.items() for number in numbers]
    with ThreadPoolExecutor(12) as pool:
        jobs = [job for group in pool.map(lambda clip: plan(*clip,entries,previous[clip[1]]),clips) for job in group]
        if sum(entry.compress_size+1024 for _,entry,_ in jobs) > 95_000_000:
            raise ValueError("Scout download exceeds budget")
        print(f"Scouting {len(jobs)} original frames",flush=True)
        records = list(pool.map(prior_batch.fetch,jobs))

    bench.pilot.choose_device()
    _, weights, cls, size = checkpoint_configs()[0]
    detector = bench.pilot.YOLO(str(weights))
    positive, gaps = defaultdict(list), defaultdict(list)
    for data,row in records:
        if row["sha256"] in old_hashes:
            continue
        old_hashes.add(row["sha256"])
        image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        game = row["source_group"]
        if row["reference_bbox"] is not None:
            fraction = background_ratio(image,row["reference_bbox"])
            if fraction < .35:
                row["reference_green_fraction"] = round(fraction,4)
                positive[game].append((fraction,data,row))
        else:
            raw = bench.detect(detector,image,cls,size,.05)
            if raw:
                box, confidence = max(raw,key=lambda item:item[1])
                row["distractor_candidate_bbox"] = box
                row["distractor_candidate_confidence"] = confidence
                gaps[game].append((-confidence,data,row))

    selected = []
    for game in CLIPS:
        key = f"soccernet_game_{game}"
        selected += diverse(positive[key],POSITIVE_LIMIT)
        selected += diverse(gaps[key],GAP_LIMIT)
    counts = Counter((row["source_group"],row["selection"]) for _,row in selected)
    if len(positive) < 2 or len(selected) < 15 or not any(row["reference_bbox"] is None for _,row in selected):
        raise ValueError(f"Insufficient variety: {counts}")
    prior_batch.publish(OUT,selected,
        "Training only. Provider boxes are optional review hints. Annotation gaps must be manually reviewed.")
    print(dict(counts),flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
