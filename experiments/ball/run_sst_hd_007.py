"""Evaluate the authors' SST Faster R-CNN checkpoint using torchvision inference."""
import argparse,time,json
from statistics import median
from .recovery_benchmark import samples
from . import run_ball_pilot as p
import cv2,pandas as pd
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from vision.ball_tracking import RecentAssociation,valid_ball,outside_people
from vision.evaluate_ball import evaluate
p.choose_device();weight=p.ROOT/'models/external/sst/model.pth'
with p.torch.serialization.safe_globals([(AnchorGenerator,'models.anchor_utils.AnchorGenerator'),argparse.Namespace]):
 ck=p.torch.load(weight,map_location='cpu',weights_only=True)
model=fasterrcnn_resnet50_fpn(weights=None,weights_backbone=None,num_classes=7,rpn_anchor_generator=ck['anchor_generator'],min_size=1080,max_size=1920)
model.load_state_dict(ck['model'],strict=True);model.eval().cuda()
del ck
sources,provenance=samples();report=dict(source='https://github.com/rvandeghen/SST',model_sha256=p.digest(weight),provenance=provenance,datasets={})
for name,generator in sources.items():
 trackers={k:RecentAssociation() for k in ('strict','raw')};rows={k:[] for k in trackers};labels=[];cached=[];prev=None;times=[]
 for n,im,label in generator():
  thumb=cv2.cvtColor(cv2.resize(im,(160,90)),cv2.COLOR_BGR2HSV);hist=cv2.calcHist([thumb],[0,1],None,[24,16],[0,180,0,256]);cv2.normalize(hist,hist)
  cut=prev is not None and cv2.compareHist(prev,hist,cv2.HISTCMP_BHATTACHARYYA)>.65;prev=hist
  if cut:
   for t in trackers.values():t.reset()
  started=time.perf_counter();tensor=p.torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).permute(2,0,1).float().cuda()/255
  with p.torch.inference_mode():det=model([tensor])[0]
  boxes=det['boxes'].cpu().tolist();classes=det['labels'].cpu().tolist();scores=det['scores'].cpu().tolist();times.append(1000*(time.perf_counter()-started))
  people=[b for b,c,s in zip(boxes,classes,scores) if c in (2,3,4,5) and s>=.2]
  cs=[dict(bbox=b,confidence=s,near_person=not outside_people(b,people),strict=valid_ball(im,b)) for b,c,s in zip(boxes,classes,scores) if c==1]
  obs={}
  for k,t in trackers.items():
   obs[k]=t.update([c for c in cs if c['strict'] or k=='raw']);rows[k].append(dict(source_frame=n,**obs[k]))
  cached.append(dict(source_frame=n,label=label,cut=cut,candidates=cs,observations=obs))
  if label:labels.append(label)
  if n%50==0:print(name,n,flush=True)
 scores={k:evaluate(pd.DataFrame(v),labels) for k,v in rows.items()}
 for k,s in scores.items():print(name,k,{a:s[a] for a in ('correct_centers','wrong_centers_on_visible_frames','missed_visible_frames','false_visible_on_not_visible_frames')},flush=True)
 report['datasets'][name]=dict(scores=scores,cache=cached,median_full_detector_ms=median(times[1:]))
 p.write_json(p.WORK/'recovery_007/sst_hd.json',report)
