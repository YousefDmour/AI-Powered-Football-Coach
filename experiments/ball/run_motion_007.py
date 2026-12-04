"""Evaluate bounded causal motion gating on research detector candidates."""
import math,json
from pathlib import Path
import pandas as pd
from vision.ball_tracking import center
from vision.evaluate_ball import evaluate
class MotionAssociation:
 def __init__(self,acquire=.95):self.acquire=acquire;self.reset()
 def reset(self):self.history=[];self.number=0
 def update(self,cs):
  n=self.number;self.number+=1
  self.history=[r for r in self.history if n-r[0]<=4]
  ranked=[]
  for c in cs:
   point=center(c['bbox']);confidence=c['confidence']
   if not self.history:
    if confidence<self.acquire:continue
    score=confidence
   else:
    age=n-self.history[-1][0];last=self.history[-1][1];distance=math.dist(point,last)
    if distance>85*min(age,2) or confidence<.3:continue
    expected=last
    if len(self.history)>=2:
     (a,p),(b,q)=self.history[-2:];expected=tuple(y+(y-x)*age/(b-a) for x,y in zip(p,q))
    error=math.dist(point,expected)
    if error>max(35,45*age):continue
    score=confidence-.35*min(1,error/(45*age))
   ranked.append((score,c,point))
  ranked.sort(key=lambda r:r[0],reverse=True)
  if ranked and (len(ranked)==1 or ranked[0][0]-ranked[1][0]>.1 or math.dist(ranked[0][2],ranked[1][2])<=20):
   _,c,p=ranked[0];self.history.append((n,p));self.history=self.history[-3:]
   return dict(state='observed',x=p[0],y=p[1],confidence=c['confidence'],bbox=c['bbox'])
  return dict(state='unknown',x=None,y=None,confidence=None,bbox=None)
if __name__=='__main__':
 root=Path('outputs/ball_training/recovery_007');results={}
 for file in ('sst','sst_hd'):
  d=json.loads((root/(file+'.json')).read_text())
  for name,ds in d['datasets'].items():
   for acquire in (.9,.95,.98):
    track=MotionAssociation(acquire);rows=[];labels=[]
    for r in ds['cache']:
     if r['cut']:track.reset()
     rows.append(dict(source_frame=r['source_frame'],**track.update(r['candidates'])))
     if r['label']:labels.append(r['label'])
    score=evaluate(pd.DataFrame(rows),labels);results[f'{file}_{name}_{acquire}']=score
    print(file,name,acquire,{k:score[k] for k in ('correct_centers','wrong_centers_on_visible_frames','missed_visible_frames','false_visible_on_not_visible_frames')})
 (root/'motion.json').write_text(json.dumps(results,indent=2))
