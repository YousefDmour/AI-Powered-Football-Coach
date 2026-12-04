"""Optional measured person context near the ball; only vetoes ambiguous control."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from vision.team_colors import classify_shirt, shirt_features


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bounds(row):
    return [float(row[k]) for k in ('x1','y1','x2','y2')]


def overlap(a, b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area_a=(a[2]-a[0])*(a[3]-a[1]);area_b=(b[2]-b[0])*(b[3]-b[1])
    union=area_a+area_b-intersection
    return intersection/union if union>0 else 0, intersection/min(area_a,area_b) if min(area_a,area_b)>0 else 0


def conflict(owner, ball, detections):
    """Return supporting detection, never a new owner or an interpolated location."""
    box=bounds(owner);height=box[3]-box[1]
    if height<=0 or owner.get('team') not in ('team_a','team_b'):
        return None
    for detection in detections:
        other=detection['bbox'];confidence=float(detection['confidence']);team=detection['team']
        if team==owner['team'] or not math.isfinite(confidence) or confidence<.4:
            continue
        if len(other)!=4 or not all(math.isfinite(v) for v in other) or other[2]<=other[0] or other[3]<=other[1]:
            continue
        iou,intersection_fraction=overlap(box,other)
        dx=max(other[0]-ball['x'],0,ball['x']-other[2]);dy=max(other[1]-ball['y'],0,ball['y']-other[3])
        distance=math.hypot(dx,dy)/height
        if team in ('team_a','team_b'):
            # A current opposing shirt in an overlapping box near the ball.
            ambiguous=confidence>=.5 and intersection_fraction>=.10 and distance<=.60
        else:
            # Do not mistake a second view of the owner for an extra person.
            ambiguous=iou<.5 and intersection_fraction<.85 and distance<=.35
        if ambiguous:
            return dict(bbox=other,team=team,confidence=confidence,distance_ratio=distance)
    return None


def load_context(path, players_csv, ball_csv, metadata):
    if not path.exists():
        return {}
    data=json.loads(path.read_text(encoding='utf-8'))
    for key in ('source_sha256','source_start_frame','processed_frames'):
        if data.get(key)!=metadata.get(key):
            raise ValueError('Control context source or window mismatch')
    if data.get('players_sha256')!=digest(players_csv) or data.get('ball_sha256')!=digest(ball_csv):
        raise ValueError('Control context track hashes mismatch')
    start=metadata['source_start_frame'];end=start+metadata['processed_frames'];result={}
    for record in data['records']:
        n=record['source_frame']
        if type(n) is not int or not start<=n<end or n in result:
            raise ValueError('Invalid or duplicate control context frame')
        if not isinstance(record['conflicts'],dict):
            raise ValueError('Invalid control context conflicts')
        result[n]=record['conflicts']
    return result


def run(players_csv, ball_csv, model, output=None):
    import cv2
    import time
    from ultralytics import YOLO
    players_csv,ball_csv,model=map(Path,(players_csv,ball_csv,model))
    output=Path(output) if output else ball_csv.with_name('control_context.json')
    if output.exists():raise FileExistsError(output)
    metadata=json.loads(ball_csv.with_name('summary.json').read_text())
    source=Path(metadata['source'])
    if digest(source)!=metadata['source_sha256']:
        raise ValueError('Source video changed')
    if Path(metadata['cached_players_csv']).resolve()!=players_csv.resolve():
        raise ValueError('Player cache differs from ball run')
    players=defaultdict(list)
    with players_csv.open(newline='') as f:
        for row in csv.DictReader(f):players[int(row['source_frame'])].append(row)
    detector=YOLO(str(model));cap=cv2.VideoCapture(str(source));records=[];started=time.perf_counter()
    try:
        with ball_csv.open(newline='') as f:
            for row in csv.DictReader(f):
                if row['state']!='observed':continue
                n=int(row['source_frame']);ball={k:float(row[k]) for k in ('x','y')};owners=[]
                for person in players[n]:
                    l,t,r,b=bounds(person)
                    if b>t and person['team'] in ('team_a','team_b') and person['track_id']:
                        distance=math.hypot(ball['x']-min(r,max(l,ball['x'])),ball['y']-b)/(b-t)
                        if distance<=.35:owners.append(person)
                if not owners:continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,n);ok,image=cap.read()
                if not ok:raise ValueError(f'Cannot decode {n}')
                x,y=round(ball['x']),round(ball['y']);h,w=image.shape[:2]
                left,top,right,bottom=max(0,x-320),max(0,y-320),min(w,x+320),min(h,y+320)
                boxes=detector.predict(image[top:bottom,left:right],classes=[0],conf=.25,imgsz=960,verbose=False)[0].boxes
                detections=[]
                for box,confidence in zip(boxes.xyxy.tolist(),boxes.conf.tolist()):
                    mapped=[box[0]+left,box[1]+top,box[2]+left,box[3]+top]
                    team,support=classify_shirt(shirt_features(image,mapped))
                    detections.append(dict(bbox=mapped,confidence=confidence,team=team,shirt_support=support))
                conflicts={}
                for owner in owners:
                    reason=conflict(owner,ball,detections)
                    if reason:conflicts[owner['track_id']]=reason
                records.append(dict(source_frame=n,detections=detections,conflicts=conflicts))
    finally:cap.release()
    report=dict(source_sha256=metadata['source_sha256'],source_start_frame=metadata['source_start_frame'],
                processed_frames=metadata['processed_frames'],players_sha256=digest(players_csv),
                ball_sha256=digest(ball_csv),model_sha256=digest(model),records=records,
                wall_seconds=round(time.perf_counter()-started,3),
                limits='Current-frame person detections only; vetoes control, never creates control or events. Same-match development thresholds.')
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(dict(examined_frames=len(records),conflict_frames=sum(bool(r['conflicts']) for r in records),wall_seconds=report['wall_seconds']),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--players',type=Path,required=True);parser.add_argument('--ball',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True);parser.add_argument('--output',type=Path)
    args=parser.parse_args();run(args.players,args.ball,args.model,args.output)
