"""Train an expanded temporal detector and measure its causal fallback with YOLO."""
import argparse
from collections import deque
import json
from pathlib import Path
import shutil

from vision.ball_dataset import validate_review
from vision.ball_tracking import BallTrack
from . import prepare_temporal_ball_002 as expansion
from . import run_temporal_ball_001 as temporal
from . import run_airborne_005 as airborne
from . import run_local_search_001 as local

bench, pilot = temporal.bench, temporal.pilot
cv2, torch, np = temporal.cv2, temporal.torch, temporal.np
RUN = expansion.ROOT / "comparison"
RESERVED = RUN / "holdout_input"
MODES = ("yolo", "yolo_with_temporal")
EVAL_FIELDS = ("source_frame","state","x","y","visibility")


def freeze(review_file):
    source_path = expansion.HOLDOUT / "manifest.json"
    manifest = pilot.read_json(source_path)
    review = json.loads(review_file.read_text(encoding="utf-8-sig"))
    labels, skipped = validate_review(manifest, review)
    if len(labels)+len(skipped) != len(manifest["frames"]) or any(
            item["status"] == "pending" for item in review["annotations"].values()):
        raise ValueError("Complete the reserved-window review")
    if not any(labels.values()):
        raise ValueError("The reserved window requires visible-ball examples")
    rows, absent = [], []
    for row in manifest["frames"]:
        if pilot.digest(expansion.HOLDOUT / row["image"]) != row["sha256"]:
            raise ValueError(f"Reviewed image changed: {row['id']}")
        mark = review["annotations"][row["id"]]
        status = mark["status"]
        if status == "not_visible":
            absent.append(row["source_frame"])
        rows.append({"source_frame":row["source_frame"],"sha256":row["sha256"],"image":row["image"],
                     "visibility":"visible" if status=="visible" else "uncertain",
                     "bbox":mark.get("bbox") if status=="visible" else None})
    numbers = [r["source_frame"] for r in rows]
    if numbers != list(range(numbers[0],numbers[0]+len(numbers))):
        raise ValueError("Reserved frames are not consecutive")
    first = manifest["frames"][0]
    clip = {k:first[k] for k in ("sequence","width","height","fps")}
    if clip["fps"] != 25:
        raise ValueError("Unexpected evaluation frame rate")
    clip.update(game=first["source_group"],frames=rows)
    (RESERVED / "images").mkdir(parents=True)
    for row in manifest["frames"]:
        shutil.copyfile(expansion.HOLDOUT / row["image"], RESERVED / row["image"])
    source = RESERVED / "source_manifest.json"
    pilot.write_json(source,{"batch_manifest_sha256":pilot.digest(source_path),"clips":[clip]})
    pilot.write_json(RESERVED / "negative_review.json",{
        "source_manifest_sha256":pilot.digest(source),
        "review_sha256":pilot.digest(review_file),
        "clips":{clip["sequence"]:{"not_visible_frames":absent}},
    })
    shutil.copyfile(review_file,RESERVED/"review.json")
    return len(absent),sum(row["visibility"]=="visible" for row in rows)


def sources():
    aerial_sources = airborne.frozen_sources()
    old_root = airborne.prior.RUN/"holdout_input"
    prior, = temporal.load_data(old_root)["clips"]
    old = pilot.read_json(airborne.prior.RUN/"holdout_comparison/report.json")
    for file,key in (("source_manifest.json","source_sha256"),("negative_review.json","review_sha256")):
        if pilot.digest(old_root/file) != old["protocol"][key]:
            raise ValueError("Earlier reviewed sequence changed")
    reserved, = temporal.load_data(RESERVED)["clips"]
    return [
        ("reserved_match", RESERVED, reserved, None),
        ("earlier_reviewed_match", old_root, prior, None),
        *[(spec["group"],root,clip,set(spec["frames"])) for root,spec,clip in aerial_sources],
    ]


def stamp(inputs):
    return {clip["sequence"]:{file:pilot.digest(root/file)
             for file in ("source_manifest.json","negative_review.json")}
             for _,root,clip,_ in inputs}


def train(review):
    pilot.choose_device()
    cv2.setNumThreads(1)
    if RUN.exists():
        raise FileExistsError(RUN)
    absent,visible=freeze(review)
    evaluation=sources()
    test_hashes={row["sha256"] for _,_,clip,_ in evaluation for row in clip["frames"]}
    records=temporal.load_training(test_hashes)
    additions=temporal.load_training(test_hashes,expansion.DATA,"reviewed_manifest.json")
    if additions["val"]:
        raise ValueError("New review should contain training examples only")
    expanded=records["train"]+additions["train"]
    training_manifest=expansion.DATA/"reviewed_manifest.json"
    protocol={"evaluation":stamp(evaluation),"training_sha256":pilot.digest(training_manifest),
              "original_training_sha256":pilot.digest(temporal.ROOT/"data/manifest.json"),
              "training_positives":sum(points[-1] is not None for _,points in expanded),
              "training_confirmed_absent":sum(points[-1] is None for _,points in expanded),
              "validation_positives":len(records["val"]), "epochs":temporal.EPOCHS,
              "holdout_visible":visible,"holdout_confirmed_absent":absent,
              "policy":"Preserve every confirmed YOLO observation. Temporal requires two measured "
                       "positions during the gap. Use only the current and previous two frames."}
    pilot.write_json(RUN/"protocol.json",protocol)
    print(protocol,flush=True)
    model=temporal.train(expanded,3)
    checkpoint=RUN/"3_frames.pt"
    torch.save(model.state_dict(),checkpoint)
    threshold,validation=temporal.validation_threshold(model,records["val"],3)
    pilot.write_json(RUN/"trained_checkpoint.json",{"sha256":pilot.digest(checkpoint),"threshold":threshold,
                     "validation":validation})
    print(f"Selected threshold {threshold} on the separate validation match",flush=True)


def replay(root,clip,ball,people,model,threshold,cls,size):
    width,height=clip["width"],clip["height"]
    yolo_track,fallback_track=BallTrack(),BallTrack()
    recent=deque(maxlen=3)
    old_hist=None
    rows={key:[] for key in MODES}
    for i,frame in enumerate(clip["frames"]):
        image=temporal.read_frame(root,frame,width,height)
        number=frame["source_frame"]
        if i==0:
            gray=temporal.grayscale(image)
            for _ in range(5):
                bench.detect(people,image,0,1280,.2)
                bench.detect(ball,image,cls,size,.05)
                temporal.predict(model,[[gray]*3],3)

        def scene():
            thumb=cv2.cvtColor(cv2.resize(image,(160,90)),cv2.COLOR_BGR2HSV)
            hist=cv2.calcHist([thumb],[0,1],None,[24,16],[0,180,0,256])
            cv2.normalize(hist,hist)
            cut=old_hist is not None and cv2.compareHist(old_hist,hist,cv2.HISTCMP_BHATTACHARYYA)>.65
            if cut:
                yolo_track.reset()
                fallback_track.reset()
                recent.clear()
            return hist

        old_hist,scene_ms=bench.elapsed_call(scene)
        persons,people_ms=bench.elapsed_call(lambda:bench.detect(people,image,0,1280,.2))
        boxes=[box for box,_ in persons]
        (primary,raw,_),ball_ms=bench.elapsed_call(lambda:bench.full_ball(ball,image,boxes,yolo_track,number,cls,size))

        def recover():
            recent.append(temporal.grayscale(image))
            if primary["state"]=="observed":
                fallback_track.reset()
                return primary,False,False
            if len(recent)<3:
                return primary,False,False
            (x,y,confidence),=temporal.predict(model,[tuple(recent)],3)
            px,py=x*width/temporal.WIDTH,y*height/temporal.HEIGHT
            candidates=([{"bbox":[px-4,py-4,px+4,py+4],"confidence":confidence}]
                        if confidence>=threshold else [])
            extra=fallback_track.update(number,candidates,global_search=True)
            return (extra,True,True) if extra["state"]=="observed" else (primary,True,False)

        (hybrid,searched,emitted),extra_ms=bench.elapsed_call(recover)
        truth=bench.ground_truth(frame)
        for name,observation,addition in zip(MODES,(primary,hybrid),(0,extra_ms)):
            row=local.frame_row(observation,frame,truth,raw,ball_ms+addition,people_ms,scene_ms)
            row.update(temporal_search=name==MODES[1] and searched,temporal_emitted=name==MODES[1] and emitted)
            rows[name].append(row)
    return rows


def summarize(rows, full):
    scores=bench.summarize(rows)
    times=np.array([r["ball_ms"]+r["people_ms"]+r["scene_ms"] for r in full])
    scores.update(p95_vision_ms=round(float(np.percentile(times,95)),2),
                  frames_within_40_ms=int((times<=40).sum()),
                  timing_frames=len(times),temporal_searches=sum(r["temporal_search"] for r in full),
                  temporal_marks=sum(r["temporal_emitted"] for r in rows))
    return scores


def evaluate():
    pilot.choose_device()
    cv2.setNumThreads(1)
    protocol=pilot.read_json(RUN/"protocol.json")
    inputs=sources()
    if protocol["evaluation"] != stamp(inputs):
        raise ValueError("Frozen evaluation changed after training")
    checkpoint=pilot.read_json(RUN/"trained_checkpoint.json")
    path=RUN/"3_frames.pt"
    if pilot.digest(path)!=checkpoint["sha256"]:
        raise ValueError("Temporal checkpoint changed")
    model=temporal.Heatmap().cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    yolo,weights,cls,size=airborne.prior.checkpoint_configs()[0]
    ball,people=pilot.YOLO(str(weights)),pilot.YOLO(str(pilot.BASELINE))
    old=pilot.read_json(airborne.prior.RUN/"holdout_comparison/report.json")
    groups={}
    clips={}
    for group,root,clip,selection in inputs:
        seq=clip["sequence"]
        rows=replay(root,clip,ball,people,model,checkpoint["threshold"],cls,size)
        if group=="earlier_reviewed_match":
            expected=old["clips"][seq]["details"][yolo]
            if any([r[key] for r in expected] != [r[key] for r in rows[MODES[0]]] for key in EVAL_FIELDS):
                raise ValueError("Earlier YOLO replay changed")
        clips[seq]=rows
        selected={name:[r for r in values if selection is None or r["source_frame"] in selection]
                  for name,values in rows.items()}
        groups.setdefault(group,[]).append((rows,selected))
        print(seq,{name:summarize(selected[name],rows[name]) for name in MODES},flush=True)
    summary={}
    for group,windows in groups.items():
        summary[group]={name:summarize([row for _,selected in windows for row in selected[name]],
                                      [row for full,_ in windows for row in full[name]])
                        for name in MODES}
    pilot.write_json(RUN/"report.json",{"protocol":protocol,"threshold":checkpoint["threshold"],
                     "timing_scope":"Full YOLO vision and causal fallback. Excludes file decoding and match analysis.",
                     "summary":summary,"clips":clips})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    stages=parser.add_subparsers(dest="stage",required=True)
    stage=stages.add_parser("train")
    stage.add_argument("--review",type=Path,required=True)
    stages.add_parser("evaluate")
    options=parser.parse_args()
    if options.stage=="train":
        train(options.review)
    else:
        evaluate()
