"""Development-only test of confirmed off-pitch measurements; never replaces baseline outputs."""
from . import run_ball_pilot as p
from vision.ball_tracking import center
from vision.evaluate_ball import evaluate
import pandas as pd
import math
import numpy as np


def main():
    root=p.ROOT/'outputs/vision/provider_validation_187'
    model=p.YOLO(str(p.WORK/'pilot_007_medium/training/weights/best.pt'))
    labels=p.read_json(root/'labels.json')['frames']
    baseline=pd.read_csv(root/'current/ball/ball_tracks.csv');rows=[];evidence=[];additions=[];cache=[]
    cap=p.cv2.VideoCapture(str(root/'source.mp4'))
    for n,base in enumerate(baseline.to_dict('records')):
        ok,im=cap.read()
        if not ok:raise ValueError('Incomplete video')
        scales=[]
        for size in (960,1280):
            boxes=model.predict(im,classes=[0],imgsz=size,conf=.35,device=0,verbose=False)[0].boxes
            candidates=[]
            for box,confidence in zip(boxes.xyxy.tolist(),boxes.conf.tolist()):
                l,t,r,b=box;w,h=r-l,b-t
                if not (3<=w<=36 and 3<=h<=36 and .4<=w/h<=2.5):continue
                patch=im[max(0,int(t)):min(im.shape[0],math.ceil(b)),max(0,int(l)):min(im.shape[1],math.ceil(r))]
                if not patch.size:continue
                hsv=p.cv2.cvtColor(patch,p.cv2.COLOR_BGR2HSV)
                if np.mean((hsv[:,:,1]<=100)&(hsv[:,:,2]>=155))<.2:continue
                candidates.append(dict(bbox=box,confidence=confidence))
            scales.append(candidates)
        agreed=[]
        for a in scales[0]:
            for b in scales[1]:
                if math.dist(center(a['bbox']),center(b['bbox']))<=8:agreed.append(a if a['confidence']>=b['confidence'] else b)
        agreed.sort(key=lambda c:c['confidence'],reverse=True)
        best=agreed[0] if agreed else None
        if best and any(math.dist(center(best['bbox']),center(c['bbox']))>20 for c in agreed[1:]):best=None
        point=center(best['bbox']) if best else None
        if not point or (evidence and math.dist(evidence[-1],point)>85):evidence=[]
        if point:evidence.append(point);evidence=evidence[-3:]
        result=dict(base)
        if base['state']!='observed' and best and len(evidence)>=3:
            result.update(state='observed',x=point[0],y=point[1],confidence=best['confidence']);additions.append(n)
        rows.append(result);cache.append(dict(source_frame=n,candidates=scales))
    cap.release()
    table=pd.DataFrame(rows);table.to_csv(root/'off_pitch_trial.csv',index=False)
    p.write_json(root/'off_pitch_probe.json',dict(baseline=evaluate(baseline,labels),trial=evaluate(table,labels),additions=additions,
        limits='Exploration on a now development-used test window. No default change; requires absent-ball and other-sequence regression evaluation.',cache=cache))
    print('added',len(additions), 'trial', {k:v for k,v in evaluate(table,labels).items() if k!='details'},flush=True)


if __name__=='__main__':main()
