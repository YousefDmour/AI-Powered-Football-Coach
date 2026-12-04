"""Development probe: five current-measurement confirmations of a stationary small ball."""
from . import run_ball_pilot as p
from vision.ball_tracking import center,valid_ball,outside_people
from vision.ball_quality import horizontal_box_visible
from collections import defaultdict
import csv
from vision.evaluate_ball import evaluate
import pandas as pd
import math


def score(model, video, baseline, labels, people=None):
    cap=p.cv2.VideoCapture(str(video));evidence=[];rows=[];added=[]
    for n,base in enumerate(baseline.to_dict('records')):
        ok,im=cap.read()
        if not ok:raise ValueError('Incomplete video')
        scales=[]
        for size in (960,1280):
            boxes=model.predict(im,classes=[0],imgsz=size,conf=.06,device=0,verbose=False)[0].boxes
            scales.append([dict(bbox=box,confidence=c) for box,c in zip(boxes.xyxy.tolist(),boxes.conf.tolist()) if valid_ball(im,box) and horizontal_box_visible(im.shape[1],box) and outside_people(box,(people or {}).get(n,[]))])
        pairs=[]
        for a in scales[0]:
            for b in scales[1]:
                if math.dist(center(a['bbox']),center(b['bbox']))<=5:pairs.append(a if a['confidence']>b['confidence'] else b)
        if evidence:pairs=[c for c in pairs if math.dist(center(c['bbox']),evidence[0])<=4]
        pairs.sort(key=lambda c:c['confidence'],reverse=True)
        best=pairs[0] if pairs else None
        if best and any(math.dist(center(best['bbox']),center(c['bbox']))>10 for c in pairs[1:]):best=None
        if not best:evidence=[]
        else:evidence.append(center(best['bbox']));evidence=evidence[-5:]
        row=dict(base)
        if best and len(evidence)==5 and base['state']!='observed':
            x,y=center(best['bbox']);row.update(state='observed',x=x,y=y,confidence=best['confidence']);added.append(n)
        rows.append(row)
    cap.release();table=pd.DataFrame(rows)
    return table,dict(baseline=evaluate(baseline,labels),trial=evaluate(table,labels),added=added)


def main():
    root=p.ROOT/'outputs/vision/provider_validation_187';model=p.YOLO(str(p.WORK/'pilot_007_medium/training/weights/best.pt'));report={}
    people=defaultdict(list)
    for row in csv.DictReader((root/'current/players/tracks.csv').open()):people[int(row['source_frame'])].append([float(row[k]) for k in ('x1','y1','x2','y2')])
    table,result=score(model,root/'source.mp4',pd.read_csv(p.ROOT/'outputs/vision/accuracy_013/development/ball_tracks.csv'),p.read_json(root/'labels.json')['frames'],people)
    table.to_csv(p.ROOT/'outputs/vision/accuracy_013/stationary_guard_trial.csv',index=False);report['provider']=result
    print('provider',len(result['added']),{k:result['trial'][k] for k in ('correct_centers','wrong_centers_on_visible_frames','missed_visible_frames')},flush=True)
    negatives=p.ROOT/'outputs/vision/validation_absence'
    for second in (75,94,224):
        _,r=score(model,negatives/f'clip_{second}.mp4',pd.read_csv(negatives/f'ball_{second}/ball_tracks.csv'),p.read_json(negatives/f'labels_{second}.json')['frames'])
        report[str(second)]=r;print(second,r['trial']['false_visible_on_not_visible_frames'],flush=True)
    p.write_json(p.ROOT/'outputs/vision/accuracy_013/stationary_guard_probe.json',dict(cases=report,limits='Exploratory same-window tuning, not held-out accuracy. No default promotion. Five current measured detections; never interpolates. Negative review is sparse.'))


if __name__=='__main__':main()
