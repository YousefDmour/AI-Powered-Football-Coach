"""Check complementary detector recovery on previously reviewed regression clips."""
from . import run_ball_pilot as pilot
from .run_grass_filter_001 import load_data
from vision.ball_tracking import RecentAssociation, valid_ball, outside_people, center
from vision.evaluate_ball import evaluate
import cv2,pandas as pd
pilot.choose_device()
models=[pilot.YOLO(str(pilot.WORK/'pilot_003_hard_negatives/training/weights/best.pt')),pilot.YOLO(str(pilot.ROOT/'models/external/pulse/ball.pt'))]
people=pilot.YOLO(str(pilot.BASELINE));report={}
for dataset in ('cone_holdout_001','continuous_002'):
 root=pilot.WORK/dataset;data=load_data(root)
 for clip in data['clips']:
  tracks=[RecentAssociation() for _ in range(3)];rows={'dual':[],'ensemble':[]};labels=[];cache=[];prev=None
  for r in clip['frames']:
   n=r['source_frame'];im=cv2.imread(str(root/r['image']));thumb=cv2.cvtColor(cv2.resize(im,(160,90)),cv2.COLOR_BGR2HSV);hist=cv2.calcHist([thumb],[0,1],None,[24,16],[0,180,0,256]);cv2.normalize(hist,hist)
   cut=prev is not None and cv2.compareHist(prev,hist,cv2.HISTCMP_BHATTACHARYYA)>.65;prev=hist
   if cut:
    for t in tracks:t.reset()
   boxes=people.predict(im,classes=[0],imgsz=1280,conf=.2,device=0,verbose=False)[0].boxes.xyxy.tolist();obs=[];cs=[]
   for track,model,size in zip(tracks,(models[0],models[0],models[1]),(960,1280,1280)):
    b=model.predict(im,classes=[0],imgsz=size,conf=.05,device=0,verbose=False)[0].boxes
    candidates=[dict(bbox=box,confidence=c,near_person=not outside_people(box,boxes)) for box,c in zip(b.xyxy.tolist(),b.conf.tolist()) if valid_ball(im,box)]
    obs.append(track.update(candidates));cs.append(candidates)
   base=next((o for o in obs[:2] if o['state']=='observed'),obs[0]);enhanced=obs[2] if base['state']!='observed' and obs[2]['state']=='observed' and obs[2]['confidence']>=.7 else base
   rows['dual'].append(dict(source_frame=n,**base));rows['ensemble'].append(dict(source_frame=n,**enhanced))
   labels.append(dict(source_frame=n,visibility=r['visibility'],center=center(r['bbox']) if r['visibility']=='visible' else None));cache.append(dict(source_frame=n,cut=cut,candidates=cs))
  scores={k:evaluate(pd.DataFrame(v),labels) for k,v in rows.items()};report[clip['sequence']]=dict(scores=scores,cache=cache,source_sha256=pilot.digest(root/'source_manifest.json'))
  for k,s in scores.items():print(clip['sequence'],k,{a:s[a] for a in ('visible_annotated_frames','correct_centers','wrong_centers_on_visible_frames','reviewed_not_visible_frames','false_visible_on_not_visible_frames')},flush=True)
  pilot.write_json(pilot.WORK/'recovery_007/regression.json',report)
