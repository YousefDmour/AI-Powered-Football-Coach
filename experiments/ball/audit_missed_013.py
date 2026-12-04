"""Attribute misses to raw detector, geometric/appearance filter, or association."""
from . import run_ball_pilot as p
from vision.ball_tracking import center,valid_ball
import math
from collections import Counter
import pandas as pd


def main():
    root=p.ROOT/'outputs/vision/provider_validation_187';out=p.ROOT/'outputs/vision/accuracy_013';out.mkdir(exist_ok=True)
    labels=p.read_json(root/'labels.json')['frames'];table=pd.read_csv(p.ROOT/'outputs/vision/fusion_demand_012/provider/ball_tracks.csv')
    models=[p.YOLO(str(p.WORK/name/'training/weights/best.pt')) for name in ('pilot_007_medium','pilot_010_medium_expanded')]
    cap=p.cv2.VideoCapture(str(root/'source.mp4'));rows=[]
    for truth,prediction in zip(labels,table.to_dict('records')):
        ok,image=cap.read()
        if not ok:raise ValueError('Incomplete source')
        if truth['visibility']!='visible':continue
        target=truth['center'];correct=prediction['state']=='observed' and math.dist((prediction['x'],prediction['y']),target)<=20
        if correct:continue
        measured=[]
        for number,model in enumerate(models):
            for size in (960,1280):
                boxes=model.predict(image,classes=[0],imgsz=size,conf=.05,device=0,verbose=False)[0].boxes
                for box,confidence in zip(boxes.xyxy.tolist(),boxes.conf.tolist()):
                    error=math.dist(center(box),target)
                    if error<=20:measured.append(dict(model=number,size=size,bbox=box,confidence=confidence,error=error,accepted=valid_ball(image,box)))
        category='raw_detection_missing' if not measured else 'filter_rejected' if not any(r['accepted'] for r in measured) else 'confirmation_or_selection'
        rows.append(dict(source_frame=truth['source_frame'],prediction_state=prediction['state'],category=category,candidates=measured))
        if len(rows)%25==0:print('audited',len(rows),flush=True)
    cap.release();p.write_json(out/'miss_audit.json',dict(source_sha256=p.digest(root/'source.mp4'),model_hashes=[p.digest(p.WORK/name/'training/weights/best.pt') for name in ('pilot_007_medium','pilot_010_medium_expanded')],counts=dict(Counter(r['category'] for r in rows)),frames=rows,limits='Reference centers used for offline diagnosis only, never as runtime inputs. Includes missed frames and wrong-center frames.'))
    print(Counter(r['category'] for r in rows),flush=True)


if __name__=='__main__':main()
