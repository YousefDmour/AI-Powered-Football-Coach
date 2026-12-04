"""Fetch consecutive SoccerNet windows for a match-disjoint temporal detector."""
import csv
import json
import math
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from .prepare_targeted_001 import fetch
from .soccernet_source import DATASET, REVISION, RemoteZip, SIZES, URL_ROOT, load_entry, parse_ini
from project_paths import PROJECT_ROOT
from vision.ball_tracking import center

ROOT = PROJECT_ROOT / "outputs/ball_training/temporal_ball_001"
TRAIN = {"4": (64,65,70,73), "6": (101,105,108,115)}
VALIDATION = {"9": (151,152,153)}


def window(split, game, sequence, entries):
    prefix = f"train/{sequence}"
    info = parse_ini(load_entry("train", entries[f"{prefix}/seqinfo.ini"]))
    meta = parse_ini(load_entry("train", entries[f"{prefix}/gameinfo.ini"]))
    if meta["gameID"] != game:
        raise ValueError(f"Unexpected source game for {sequence}")
    w, h, count, fps = (int(info[key]) for key in ("imWidth","imHeight","seqLength","frameRate"))
    if fps != 25:
        raise ValueError(f"Unexpected FPS for {sequence}")
    balls = {int(key.removeprefix("trackletid_")) for key,value in meta.items()
             if key.startswith("trackletid_") and value.split(";")[0].strip().lower() == "ball"}
    labels = defaultdict(list)
    gt = load_entry("train", entries[f"{prefix}/gt/gt.txt"]).decode("utf-8-sig")
    for n, track, x, y, width, height, *_ in csv.reader(gt.splitlines()):
        if int(track) in balls:
            x,y,width,height = map(float,(x,y,width,height))
            box = [max(0,x),max(0,y),min(w,x+width),min(h,y+height)]
            if box[0] < box[2] and box[1] < box[3]:
                labels[int(n)].append(box)
    refs = {n: boxes[0] for n,boxes in labels.items() if len(boxes)==1}
    window_size = 48 if split=="train" else 36
    positions = {n:center(box) for n,box in refs.items()}
    motion = {n:min(30, math.dist(positions[n-2],positions[n+2])/4)
              for n in positions if n-2 in positions and n+2 in positions}
    choices = [n for n in range(1,count-window_size+2,8)
               if sum(i in refs for i in range(n+2,n+window_size)) >= .8*(window_size-2)]
    if not choices:
        raise ValueError(f"No usable temporal window: {sequence}")
    start = max(choices,key=lambda n:sum(motion.get(i,0) for i in range(n,n+window_size)))
    jobs = []
    for n in range(start,start+window_size):
        name = f"{n:06}.jpg"
        jobs.append(("train",entries[f"{prefix}/img1/{name}"],{
            "id":f"{sequence}_{n:06}","image":f"images/{sequence}/{name}","source_frame":n,
            "width":w,"height":h,"bbox":refs.get(n),
        }))
    return {"split":split,"sequence":sequence,"game":game,"fps":fps,"jobs":jobs}


def main():
    output=ROOT/"data"
    if output.exists():
        raise FileExistsError(output)
    with zipfile.ZipFile(RemoteZip(f"{URL_ROOT}/train.zip",SIZES["train"])) as archive:
        entries={item.filename:item for item in archive.infolist()}
    plan=[(split,game,f"SNMOT-{n:03}") for split,groups in (("train",TRAIN),("val",VALIDATION))
          for game,seqs in groups.items() for n in seqs]
    with ThreadPoolExecutor(14) as pool:
        clips=list(pool.map(lambda row:window(*row,entries),plan))
        total=sum(info.compress_size+1024 for clip in clips for _,info,_ in clip["jobs"])
        if total > 170_000_000:
            raise ValueError(f"Download budget exceeded: {total}")
        output.mkdir(parents=True)
        for clip in clips:
            jobs=clip.pop("jobs")
            (output/"images"/clip["sequence"]).mkdir(parents=True)
            clip["frames"]=[]
            for data,row in pool.map(fetch,jobs):
                (output/row["image"]).write_bytes(data)
                clip["frames"].append(row)
            print(clip["split"],clip["sequence"],len(clip["frames"]),flush=True)
    rows=[row for clip in clips for row in clip["frames"]]
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source frame")
    (output/"manifest.json").write_text(json.dumps({"dataset":DATASET,"revision":REVISION,
        "selection":"Fixed-length motion-rich windows with one provider ball track. Label gaps are unknown.",
        "clips":clips},indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
