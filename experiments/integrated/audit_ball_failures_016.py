"""Bounded raw-ball failure attribution; references are used only after inference."""
from pathlib import Path
from collections import Counter
import math
import numpy as np
from experiments.ball import run_ball_pilot as p
from vision.ball_tracking import center,valid_ball

ROOT=p.ROOT/'outputs/vision/integrated_016'

def main():
    out=ROOT/'raw_ball_audit.json'
    if out.exists():raise FileExistsError(out)
    failures=p.read_json(ROOT/'saved_candidate_audit.json')['examples']['no_saved_accepted_nearby']
    numbers=sorted({failures[round(i*(len(failures)-1)/31)]['source_frame'] for i in range(32)})
    labels={r['source_frame']:r for r in p.read_json(p.ROOT/'outputs/vision/provider_validation_191/labels.json')['frames']}
    source=p.ROOT/'outputs/vision/provider_validation_191/source.mp4'
    models=[p.YOLO(str(p.WORK/name/'training/weights/best.pt')) for name in ['pilot_007_medium','pilot_010_medium_expanded']]
    cap=p.cv2.VideoCapture(str(source));records=[];p.cv2.setNumThreads(2)
    try:
        for n in numbers:
            cap.set(p.cv2.CAP_PROP_POS_FRAMES,n);ok,image=cap.read()
            if not ok:raise ValueError('Cannot decode audit frame')
            near=[]
            for model_id,model in enumerate(models):
                for size in [960,1280]:
                    result=model.predict(image,classes=[0],imgsz=size,conf=.05,device=0,verbose=False)[0]
                    for box,confidence in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist()):
                        error=math.dist(center(box),labels[n]['center'])
                        if error>20:continue
                        w,h=box[2]-box[0],box[3]-box[1];x,y=center(box);radius=max(14,int(max(w,h)*2))
                        patch=image[max(0,int(box[1])):min(image.shape[0],int(box[3])+1),max(0,int(box[0])):min(image.shape[1],int(box[2])+1)]
                        neighborhood=image[max(0,int(y)-radius):min(image.shape[0],int(y)+radius),max(0,int(x)-radius):min(image.shape[1],int(x)+radius)]
                        hsv=p.cv2.cvtColor(patch,p.cv2.COLOR_BGR2HSV) if patch.size else np.zeros((1,1,3))
                        white=float(np.mean((hsv[:,:,1]<=100)&(hsv[:,:,2]>=155)))
                        hsv=p.cv2.cvtColor(neighborhood,p.cv2.COLOR_BGR2HSV) if neighborhood.size else np.zeros((1,1,3))
                        green=float(np.mean((hsv[:,:,0]>=35)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>=45)&(hsv[:,:,2]>=35)))
                        valid=valid_ball(image,box)
                        reason='accepted' if valid else 'size_or_aspect' if not (3<=w<=36 and 3<=h<=36 and .4<=w/h<=2.5) else 'white_appearance' if white<.2 else 'pitch_neighborhood'
                        near.append(dict(model=model_id,imgsz=size,bbox=box,confidence=confidence,error=error,accepted=valid,reason=reason,white_fraction=white,green_fraction=green))
            category='raw_detection_missing' if not near else 'filter_rejected' if not any(r['accepted'] for r in near) else 'accepted_but_not_logged_or_selected'
            records.append(dict(source_frame=n,category=category,candidates=near));print('audit',len(records),'/',len(numbers),category,flush=True)
    finally:cap.release()
    result=dict(source_sha256=p.digest(source),sample_policy='32uniformlyspacedframesamong321visiblefailureswithnosavedacceptedproposalwithin20px',counts=dict(Counter(r['category'] for r in records)),filter_reasons=dict(Counter(c['reason'] for r in records if r['category']=='filter_rejected' for c in r['candidates'])),records=records,limits='Small deterministic diagnostic sample, not a new accuracy evaluation. Ground-truth centers select/score audit frames only; every model input is the full original image. No inference thresholds or weights changed.')
    p.write_json(out,result);print(result['counts'],result['filter_reasons'],flush=True)

if __name__=='__main__':main()
