"""Development probe: require measured motion distinct from local background."""
import cv2
import math
import numpy as np
import pandas as pd
from . import run_ball_pilot as p
from .run_grass_filter_001 import load_data
from vision.evaluate_ball import evaluate


def residual(previous,current,point,last):
    mask=np.zeros(previous.shape[:2],np.uint8);x,y=map(round,last)
    cv2.rectangle(mask,(max(0,x-70),max(0,y-70)),(min(mask.shape[1]-1,x+70),min(mask.shape[0]-1,y+70)),255,-1)
    cv2.circle(mask,(x,y),14,0,-1)
    a=cv2.cvtColor(previous,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY)
    features=cv2.goodFeaturesToTrack(a,maxCorners=60,qualityLevel=.01,minDistance=5,mask=mask)
    if features is None or len(features)<8:return None,0
    tracked,status,error=cv2.calcOpticalFlowPyrLK(a,b,features,None,winSize=(21,21),maxLevel=2)
    if tracked is None:return None,0
    keep=(status.ravel()==1)&np.isfinite(tracked.reshape(-1,2)).all(axis=1)&(error.ravel()<30)
    if keep.sum()<8:return None,int(keep.sum())
    delta=tracked.reshape(-1,2)[keep]-features.reshape(-1,2)[keep]
    background=np.median(delta,axis=0)
    motion=np.asarray(point)-np.asarray(last)
    return float(np.linalg.norm(motion-background)),int(keep.sum())


def filter_table(table,read_image,labels):
    previous_image=None;previous_row=None;rows=[];diagnostics=[]
    for row in table.to_dict('records'):
        n=int(row['source_frame']);image=read_image(n);result=dict(row)
        if row.get('origin') in ('off_pitch_agreement','airborne_agreement'):
            score,count=None,0
            if previous_row and previous_row.get('origin') in ('off_pitch_agreement','airborne_agreement') and n==int(previous_row['source_frame'])+1:
                score,count=residual(previous_image,image,(row['x'],row['y']),(previous_row['x'],previous_row['y']))
            if score is None or score<3:result.update(state='unknown',x=None,y=None,confidence=None,origin=None)
            diagnostics.append(dict(source_frame=n,motion_residual=score,tracked_background_features=count,accepted=result['state']=='observed'))
        rows.append(result);previous_row=row;previous_image=image
    return pd.DataFrame(rows),dict(score=evaluate(pd.DataFrame(rows),labels),motion=diagnostics)


def main():
    root=p.ROOT/'outputs/vision/accuracy_013';report={}
    for dataset in ('cone_holdout_001','continuous_002'):
        source=p.WORK/dataset
        for clip in load_data(source)['clips']:
            name=clip['sequence'];folder=root/'regression'/name;images={r['source_frame']:source/r['image'] for r in clip['frames']}
            table=pd.read_csv(folder/'quality.csv');labels=p.read_json(folder/'references.json')['frames']
            result,score=filter_table(table,lambda n:p.cv2.imread(str(images[n])),labels);report[name]=score
            result.to_csv(folder/'motion_probe.csv',index=False)
    source=p.ROOT/'outputs/vision/provider_validation_187';cap=cv2.VideoCapture(str(source/'source.mp4'));images={};n=0
    while True:
        ok,im=cap.read()
        if not ok:break
        images[n]=im;n+=1
    cap.release();table=pd.read_csv(root/'development/ball_tracks.csv');labels=p.read_json(source/'labels.json')['frames']
    result,score=filter_table(table,lambda n:images[n],labels);report['provider']=score;result.to_csv(root/'motion_probe.csv',index=False)
    p.write_json(root/'background_motion_probe.json',dict(cases=report,minimum_motion_residual=3,minimum_features=8,limits='Exploratory camera-relative motion filter on already used development/regression clips, no default promotion.'))
    for name,row in report.items():print(name,{k:row['score'][k] for k in ('correct_centers','wrong_centers_on_visible_frames','false_visible_on_not_visible_frames')},flush=True)


if __name__=='__main__':main()
