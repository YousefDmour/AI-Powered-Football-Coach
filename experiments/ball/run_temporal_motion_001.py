"""Check whether a temporal fallback moves independently of the background."""
import argparse
from collections import Counter, deque
import math
import time

from . import run_temporal_fallback_002 as fallback

bench, pilot, cv2, np = fallback.bench, fallback.pilot, fallback.cv2, fallback.np
ROOT = pilot.WORK / "temporal_motion_001"
FRESH = ROOT / "fresh"
MODE = "motion_guard"
CONTROL = "confirmation_only"
MIN_MOTION = 2.5
MAX_MOTION = 25.
MIN_DIRECTION_COSINE = .5
MIN_INLIERS = 10
MIN_INLIER_RATIO = .60


def relative_motion(previous, image, before, now):
    """Measure displacement left over after aligning nearby background features."""
    mask = np.zeros_like(previous)
    location = tuple(int(round(value)) for value in before)
    cv2.circle(mask,location,92,255,-1)
    cv2.circle(mask,location,12,0,-1)
    points = cv2.goodFeaturesToTrack(previous,90,.015,6,mask=mask)
    if points is None or len(points)<MIN_INLIERS:
        return None
    forward, flags, _ = cv2.calcOpticalFlowPyrLK(previous,image,points,None)
    if forward is None:
        return None
    back, reverse_flags, _ = cv2.calcOpticalFlowPyrLK(image,previous,forward,None)
    if back is None:
        return None
    good = (flags[:,0]==1) & (reverse_flags[:,0]==1) & (
        np.linalg.norm((points-back)[:,0],axis=1)<=1.)
    if int(good.sum())<MIN_INLIERS:
        return None
    affine,inliers = cv2.estimateAffinePartial2D(points[good,0],forward[good,0],method=cv2.RANSAC,
                                                ransacReprojThreshold=1.6,maxIters=250)
    if affine is None or inliers is None or int(inliers.sum())<MIN_INLIERS or inliers.mean()<MIN_INLIER_RATIO:
        return None
    projected = affine @ np.array([*before,1.])
    return np.asarray(now)-projected


def motion_reason(motions):
    if len(motions)<2:
        return "waiting_for_three_positions"
    lengths = [float(np.linalg.norm(step)) for step in motions]
    if min(lengths)<MIN_MOTION:
        return "follows_background"
    if max(lengths)>MAX_MOTION:
        return "excessive_step"
    cosine = float(np.dot(*motions))/(lengths[0]*lengths[1])
    return "independent_motion" if cosine>=MIN_DIRECTION_COSINE else "inconsistent_direction"


def gate(root, clip, baseline, hybrid):
    result=[]
    previous=None
    previous_point=None
    motions=deque(maxlen=2)
    width,height=clip["width"],clip["height"]
    for frame,primary,candidate in zip(clip["frames"],baseline,hybrid,strict=True):
        number=frame["source_frame"]
        if primary["source_frame"]!=number or candidate["source_frame"]!=number:
            raise ValueError("Stored prediction frame does not match source")
        if primary["visibility"]!=frame["visibility"] or candidate["visibility"]!=frame["visibility"]:
            raise ValueError("Stored prediction visibility does not match source")
        if not candidate["temporal_emitted"]:
            previous=None
            previous_point=None
            motions.clear()
            result.append({**candidate,"motion_gate":"not_needed","motion_ms":0.})
            continue

        image=fallback.temporal.read_frame(root,frame,width,height)
        started=time.perf_counter()
        gray=fallback.temporal.grayscale(image)
        point=(candidate["x"]*fallback.temporal.WIDTH/width,candidate["y"]*fallback.temporal.HEIGHT/height)
        reason="waiting_for_three_positions"
        if previous is not None:
            movement=relative_motion(previous,gray,previous_point,point)
            if movement is None:
                motions.clear()
                reason="insufficient_background"
            else:
                motions.append(movement)
                reason=motion_reason(motions)
        previous,previous_point=gray,point
        extra_ms=(time.perf_counter()-started)*1000
        chosen=candidate if reason=="independent_motion" else primary
        result.append({**chosen,"ball_ms":candidate["ball_ms"]+extra_ms,
                       "temporal_search":candidate["temporal_search"],
                       "motion_gate":reason,"motion_ms":extra_ms})
    return result


def confirmation_control(baseline, hybrid):
    """Isolate the effect of waiting for a third consecutive temporal mark."""
    streak = 0
    rows = []
    for primary,candidate in zip(baseline,hybrid,strict=True):
        streak = streak+1 if candidate["temporal_emitted"] else 0
        chosen = primary if 0<streak<3 else candidate
        rows.append({**chosen,"ball_ms":candidate["ball_ms"],"temporal_search":candidate["temporal_search"]})
    return rows


def metrics(windows):
    output={}
    for mode in (*fallback.MODES,CONTROL,MODE):
        full=[row for rows,_ in windows for row in rows[mode]]
        selected=[row for rows,frames in windows for row in rows[mode]
                  if frames is None or row["source_frame"] in frames]
        stats=fallback.summarize(selected,full)
        clip_scores=[bench.summarize([row for row in rows[mode]
                       if frames is None or row["source_frame"] in frames]) for rows,frames in windows]
        stats["longest_correct_run_frames"]=max(score["longest_correct_run_frames"] for score in clip_scores)
        stats["correct_segments"]=sum(score["correct_segments"] for score in clip_scores)
        if mode==MODE:
            stats["gate_reasons"]=dict(Counter(r["motion_gate"] for r in selected))
        output[mode]=stats
    return output


def run():
    cv2.setNumThreads(1)
    prior=pilot.read_json(fallback.RUN/"report.json")
    inputs=fallback.sources()
    if fallback.stamp(inputs)!=prior["protocol"]["evaluation"]:
        raise ValueError("Stored experiment inputs changed")
    fresh,=fallback.temporal.load_data(FRESH)["clips"]
    fresh_hashes={row["sha256"] for row in fresh["frames"]}
    for source in (fallback.temporal.ROOT/"data/manifest.json",fallback.expansion.DATA/"reviewed_manifest.json"):
        known=pilot.read_json(source)
        if fresh_hashes & {row["sha256"] for clip in known["clips"] for row in clip["frames"]}:
            raise ValueError("New clip overlaps training")
    inputs.append(("fresh_clip",FRESH,fresh,None))
    checkpoint=pilot.read_json(fallback.RUN/"trained_checkpoint.json")
    path=fallback.RUN/"3_frames.pt"
    if pilot.digest(path)!=checkpoint["sha256"] or checkpoint["threshold"]!=prior["threshold"]:
        raise ValueError("Fallback model or threshold changed")
    pilot.choose_device()
    model=fallback.temporal.Heatmap().cuda().eval()
    model.load_state_dict(fallback.torch.load(path,map_location="cpu",weights_only=True))
    _,weights,cls,size=fallback.airborne.prior.checkpoint_configs()[0]
    ball,people=pilot.YOLO(str(weights)),pilot.YOLO(str(pilot.BASELINE))
    groups,details={},{}
    for group,root,clip,selected in inputs:
        sequence=clip["sequence"]
        rows=prior["clips"].get(sequence)
        if rows is None:
            rows=fallback.replay(root,clip,ball,people,model,checkpoint["threshold"],cls,size)
        else:
            rows=dict(rows)
        rows[CONTROL]=confirmation_control(*(rows[name] for name in fallback.MODES))
        rows[MODE]=gate(root,clip,*(rows[name] for name in fallback.MODES))
        groups.setdefault(group,[]).append((rows,selected))
        details[sequence]=rows
    summary={group:metrics(windows) for group,windows in groups.items()}
    pilot.write_json(ROOT/"report.json",{"protocol":{"evaluation":fallback.stamp(inputs),
        "min_motion_input_px":MIN_MOTION,"max_motion_input_px":MAX_MOTION,
        "min_direction_cosine":MIN_DIRECTION_COSINE,"min_background_inliers":MIN_INLIERS,
        "min_background_inlier_ratio":MIN_INLIER_RATIO,
        "scope":"Earlier saved tracker outputs are replayed. SNMOT-118 is a new sequence from previously evaluated game 7.",
        "timing_scope":"The additional gate time excludes image decoding. On older clips the report adds it to cached vision timings."},
        "summary":summary,"clips":details})
    for group,stats in summary.items():
        print(group,{mode:(score["correct"],score["visible"],score["false_marks"],
                            score["reviewed_negative"],score["p95_vision_ms"])
                     for mode,score in stats.items()},flush=True)
        print(stats[MODE]["gate_reasons"],flush=True)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
