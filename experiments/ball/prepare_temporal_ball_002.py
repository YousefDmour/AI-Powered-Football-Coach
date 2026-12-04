"""Prepare consecutive training windows and separate manual review batches."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from itertools import groupby
import zipfile

from project_paths import PROJECT_ROOT
from vision.ball_dataset import write_json
from . import prepare_targeted_001 as labeler
from . import prepare_temporal_ball_001 as previous
from .soccernet_source import DATASET, REVISION, RemoteZip, SIZES, URL_ROOT, load_entry, parse_ini

ROOT = previous.ROOT.with_name("temporal_ball_002")
DATA = ROOT / "data"
REVIEW = PROJECT_ROOT / "outputs/ball_dataset/temporal_train_review_002"
HOLDOUT = PROJECT_ROOT / "outputs/ball_dataset/temporal_holdout_002"
COUNT = 50
ANCHORS = {4: ((64,421),(65,251),(70,94),(71,497)), 6: ((104,576),(105,462),(108,648),(115,203))}


def index(split):
    with zipfile.ZipFile(RemoteZip(f"{URL_ROOT}/{split}.zip", SIZES[split])) as archive:
        return {item.filename:item for item in archive.infolist()}


def training_metadata(sequence, game, entries):
    prefix = f"train/{sequence}"
    info = parse_ini(load_entry("train", entries[f"{prefix}/seqinfo.ini"]))
    meta = parse_ini(load_entry("train", entries[f"{prefix}/gameinfo.ini"]))
    if int(meta["gameID"]) != game or int(info["frameRate"]) != 25:
        raise ValueError(f"Unexpected metadata: {sequence}")
    width, height, length = (int(info[key]) for key in ("imWidth","imHeight","seqLength"))
    tracks = {int(key.removeprefix("trackletid_")) for key,value in meta.items()
              if key.startswith("trackletid_") and value.split(";")[0].strip().lower()=="ball"}
    boxes = {}
    data = load_entry("train",entries[f"{prefix}/gt/gt.txt"]).decode("utf-8-sig")
    for n,track,x,y,w,h,*_ in csv.reader(data.splitlines()):
        if int(track) in tracks:
            x,y,w,h = map(float,(x,y,w,h))
            box = [max(0,x),max(0,y),min(width,x+w),min(height,y+h)]
            if box[0] < box[2] and box[1] < box[3]:
                boxes.setdefault(int(n),[]).append(box)
    return {"sequence":sequence,"game":str(game),"fps":25,"length":length,
            "width":width,"height":height,"boxes":boxes}


def contiguous_gaps(boxes, length):
    for present, run in groupby(range(1,length+1),key=boxes.__contains__):
        if not present:
            frames = list(run)
            if len(frames) >= 26:
                yield frames[0],frames[-1]


def free_windows(clip, used):
    previous_frames = used.get(clip["sequence"],set())
    return [start for start in range(1,clip["length"]-COUNT+2)
            if not previous_frames.intersection(range(start,start+COUNT))]


def training_plan(entries, pool):
    prior = json.loads((previous.ROOT/"data/manifest.json").read_text(encoding="utf-8"))
    used = {clip["sequence"]:{row["source_frame"] for row in clip["frames"]} for clip in prior["clips"]}
    active = [(game,f"SNMOT-{n:03}") for game,numbers in ((4,range(60,78)),(6,range(97,116))) for n in numbers]
    metadata = {seq:clip for (_,seq),clip in zip(active,pool.map(
        lambda pair:training_metadata(pair[1],pair[0],entries),active),strict=True)}
    plans = []
    for game, anchors in ANCHORS.items():
        selected = {f"SNMOT-{number:03}" for number,_ in anchors}
        for number, target in anchors:
            sequence = f"SNMOT-{number:03}"
            clip = metadata[sequence]
            options = [start for start in free_windows(clip,used) if start+2 <= target < start+COUNT]
            start = min(options,key=lambda start:abs(start+COUNT//2-target))
            plans.append((clip,start,"flight"))
        gap_windows = []
        for sequence,clip in metadata.items():
            if clip["game"] != str(game) or sequence in selected:
                continue
            starts = free_windows(clip,used)
            for left,right in contiguous_gaps(clip["boxes"],clip["length"]):
                start = min(starts,key=lambda start:abs(start+COUNT//2-(left+right)//2))
                overlap = max(0,min(start+COUNT-1,right)-max(start,left)+1)
                if overlap >= 24:
                    gap_windows.append((overlap,sequence,start,clip))
        for _,sequence,start,clip in sorted(gap_windows,key=lambda item:(-item[0],item[1],item[2])):
            if sequence in selected:
                continue
            selected.add(sequence)
            plans.append((clip,start,"visibility_gap"))
            if len(selected) == 6:
                break
        if len(selected) != 6:
            raise ValueError(f"Too few distinct gap windows in game {game}")
    return plans


def frame_job(entries, split, clip, number):
    seq = clip["sequence"]
    filename = f"{number:06}.jpg"
    identifier = f"{seq}_{number:06}"
    boxes = clip.get("boxes",{}).get(number,[])
    return split,entries[f"{split}/{seq}/img1/{filename}"],{
        "id":identifier,"image":f"images/{seq}/{filename}","source_frame":number,
        "width":clip["width"],"height":clip["height"],
        "bbox":boxes[0] if len(boxes)==1 else None,
        "visibility":"visible" if len(boxes)==1 else "uncertain",
    }


def manual_row(clip, row):
    return {"id":row["id"],"image":f"images/{row['id']}.jpg","source_frame":row["source_frame"],
            "time_seconds":round((row["source_frame"]-1)/clip["fps"],3),
            "width":row["width"],"height":row["height"],"source_group":f"soccernet_game_{clip['game']}",
            "sequence":clip["sequence"],"fps":clip["fps"],"sha256":row["sha256"],
            "reference_bbox":row["bbox"]}


def training():
    if DATA.exists() or REVIEW.exists():
        raise FileExistsError("Training data or review batch already exists")
    entries = index("train")
    prepared, sample = [], []
    with ThreadPoolExecutor(16) as pool:
        plans = training_plan(entries,pool)
        jobs = [(clip, kind, [frame_job(entries,"train",clip,n) for n in range(start,start+COUNT)])
                for clip,start,kind in plans]
        budget = sum(entry.compress_size+1024 for _,_,items in jobs for _,entry,_ in items)
        if budget > 240_000_000:
            raise ValueError(f"Download exceeds budget: {budget}")
        print(f"Fetching {len(jobs)} training windows / {budget/1e6:.1f} MB maximum",flush=True)
        all_jobs = [item for _,_,items in jobs for item in items]
        downloaded = list(pool.map(labeler.fetch,all_jobs))
    hashes = {row["sha256"] for _,row in downloaded}
    if len(hashes)!=len(downloaded):
        raise ValueError("Duplicate training image")
    prior = json.loads((previous.ROOT/"data/manifest.json").read_text(encoding="utf-8"))
    if hashes & {row["sha256"] for clip in prior["clips"] for row in clip["frames"]}:
        raise ValueError("Training overlaps the earlier temporal windows")
    for i,(clip,kind,_) in enumerate(jobs):
        batch = downloaded[i*COUNT:(i+1)*COUNT]
        (DATA/"images"/clip["sequence"]).mkdir(parents=True)
        for data,row in batch:
            (DATA/row["image"]).write_bytes(data)
        review_rows = batch[3::6] if kind=="visibility_gap" else batch[6::12]
        sample.extend((data,manual_row(clip,row)) for data,row in review_rows)
        prepared.append({key:clip[key] for key in ("sequence","game","fps","width","height")} |
                        {"split":"train","selection":kind,"frames":[row for _,row in batch]})
        print(clip["sequence"],kind,batch[0][1]["source_frame"],batch[-1][1]["source_frame"],flush=True)
    write_json(DATA/"manifest.json",{"dataset":DATASET,"revision":REVISION,"clips":prepared})
    labeler.publish(REVIEW,sample,"Spot review only. Provider boxes are hints. Unlabeled source frames remain uncertain.")
    print("Training windows ready",len(prepared),len(downloaded),flush=True)


def holdout(sequence,start,count):
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    split = labeler.CHALLENGE
    entries = index(split)
    info = parse_ini(load_entry(split,entries[f"{split}/{sequence}/seqinfo.ini"]))
    w,h,fps,length = (int(info[key]) for key in ("imWidth","imHeight","frameRate","seqLength"))
    if fps!=25 or not 1<=start<=start+count-1<=length or sequence==labeler.HOLDOUT_SEQUENCE:
        raise ValueError("Unexpected challenge evaluation window")
    clip = {"sequence":sequence,"game":f"challenge2023_{sequence}","fps":fps,"width":w,"height":h}
    jobs = [frame_job(entries,split,clip,n) for n in range(start,start+count)]
    if sum(entry.compress_size+1024 for _,entry,_ in jobs)>45_000_000:
        raise ValueError("Holdout exceeds budget")
    with ThreadPoolExecutor(14) as pool:
        results = list(pool.map(labeler.fetch,jobs))
    labeler.publish(HOLDOUT,[(data,manual_row(clip,row)) for data,row in results],
                    "Evaluation only. Official challenge footage. Complete the reference review before model inference.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    subs.add_parser("train")
    reserve=subs.add_parser("holdout")
    reserve.add_argument("sequence")
    reserve.add_argument("start",type=int)
    reserve.add_argument("count",type=int)
    args=parser.parse_args()
    if args.command=="train":
        training()
    else:
        holdout(args.sequence,args.start,args.count)
