"""Reproducible causal ball benchmark with image/review provenance checks."""
import argparse
import json
import time
from pathlib import Path
from statistics import median
from . import run_ball_pilot as pilot
import cv2
import pandas as pd
from vision.ball_tracking import RecentAssociation, center, outside_people, valid_ball
from vision.evaluate_ball import evaluate

ROOT=pilot.ROOT
WORK=pilot.WORK

def samples():
    source=WORK/'local_search_holdout_001'
    correction=pilot.read_json(ROOT/'outputs/ball_dataset/snmot123_reference_review_001/corrections.json')
    negative=pilot.read_json(source/'negative_review.json')
    assert pilot.digest(source/'source_manifest.json')==correction['source_sha256']==negative['source_manifest_sha256']
    clip=next(c for c in pilot.read_json(source/'source_manifest.json')['clips'] if c['sequence']=='SNMOT-123')
    absent=set(negative['clips']['SNMOT-123']['not_visible_frames'])
    def soccer():
        for r in clip['frames']:
            path=source/r['image']; assert pilot.digest(path)==r['sha256']
            n=r['source_frame']; a=correction['annotations'].get(str(n))
            vis=a['status'] if a else 'not_visible' if n in absent else r['visibility']
            yield n,cv2.imread(str(path)),dict(source_frame=n,visibility=vis,center=center(a['bbox'] if a else r['bbox']) if vis=='visible' else None)
    local=ROOT/'outputs/ball_dataset/minute_continuous_eval_001'
    meta=pilot.read_json(local/'manifest.json'); review=pilot.read_json(local/'review.json')
    video=Path(meta['source']); assert pilot.digest(video)==meta['source_sha256']
    annotations={r['source_frame']:review['annotations'][r['id']] for r in meta['frames']}
    def local_frames():
        cap=cv2.VideoCapture(str(video))
        try:
            for n in range(max(annotations)+1):
                ok,image=cap.read()
                if not ok:raise ValueError(f'Missing video frame {n}')
                a=annotations.get(n)
                yield n,image,(dict(source_frame=n,visibility=a['status'],center=center(a['bbox']) if a['bbox'] else None) if a else None)
        finally:cap.release()
    provenance=dict(source_sha256=correction['source_sha256'],correction_sha256=pilot.digest(ROOT/'outputs/ball_dataset/snmot123_reference_review_001/corrections.json'),local_video_sha256=meta['source_sha256'],local_review_sha256=pilot.digest(local/'review.json'))
    return {'soccer':soccer,'local':local_frames},provenance

def run(weights,output,sizes=(960,1280)):
    pilot.choose_device();model=pilot.YOLO(str(weights))
    classes=[i for i,name in model.names.items() if name.lower() in ('ball','sports ball')]
    if len(classes)!=1:raise ValueError(f'Ball class ambiguous: {model.names}')
    generators,provenance=samples(); result=dict(weights=str(weights.resolve()),model_sha256=pilot.digest(weights),provenance=provenance,datasets={})
    for name,generator in generators.items():
        person_model=pilot.YOLO(str(pilot.BASELINE)) if name=='soccer' else None
        people=pd.read_csv(ROOT/'outputs/vision/video_dashboard_minute_001/players/tracks.csv').groupby('source_frame') if name=='local' else None
        trackers={str(s):RecentAssociation() for s in sizes}; rows={k:[] for k in trackers}; labels=[]; cache=[]; previous=None
        for n,image,label in generator():
            thumb=cv2.cvtColor(cv2.resize(image,(160,90)),cv2.COLOR_BGR2HSV)
            hist=cv2.calcHist([thumb],[0,1],None,[24,16],[0,180,0,256]);cv2.normalize(hist,hist)
            cut=previous is not None and cv2.compareHist(previous,hist,cv2.HISTCMP_BHATTACHARYYA)>.65;previous=hist
            if cut:
                for t in trackers.values():t.reset()
            boxes=(people.get_group(n)[['x1','y1','x2','y2']].values.tolist() if n in people.groups else []) if people is not None else person_model.predict(image,classes=[0],conf=.2,imgsz=1280,device=0,verbose=False)[0].boxes.xyxy.tolist()
            entry=dict(source_frame=n,label=label,cut=cut,candidates={},observations={},milliseconds={})
            for size in sizes:
                key=str(size); started=time.perf_counter()
                b=model.predict(image,classes=classes,conf=.05,imgsz=size,device=0,verbose=False)[0].boxes
                candidates=[dict(bbox=box,confidence=c,near_person=not outside_people(box,boxes),strict=valid_ball(image,box)) for box,c in zip(b.xyxy.tolist(),b.conf.tolist())]
                obs=trackers[key].update([c for c in candidates if c['strict']])
                entry['candidates'][key]=candidates;entry['observations'][key]=obs;entry['milliseconds'][key]=1000*(time.perf_counter()-started)
                rows[key].append(dict(source_frame=n,**obs))
            cache.append(entry)
            if label:labels.append(label)
            if n%50==0:print(name,n,flush=True)
        scores={k:evaluate(pd.DataFrame(v),labels) for k,v in rows.items()}
        for k,s in scores.items():
            s['limits']='Reused reviewed development sequences; not a new independent test. External model training overlap unknown.'
            s['median_ball_ms']=median(r['milliseconds'][k] for r in cache[1:])
            print(name,k,{a:s[a] for a in ('correct_centers','wrong_centers_on_visible_frames','missed_visible_frames','false_visible_on_not_visible_frames')},flush=True)
        result['datasets'][name]=dict(scores=scores,cache=cache)
        output.parent.mkdir(parents=True,exist_ok=True);pilot.write_json(output,result)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--weights',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--sizes',type=int,nargs='+',default=[960,1280]);args=parser.parse_args()
    run(args.weights,args.output,args.sizes)
