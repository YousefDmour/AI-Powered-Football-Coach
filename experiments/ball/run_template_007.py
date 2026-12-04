"""Test visual template recovery; annotations are used only for final scoring."""
from pathlib import Path
from experiments.ball import run_ball_pilot as pilot
import json, math, cv2, numpy as np, pandas as pd
from vision.ball_tracking import RecentAssociation
from vision.evaluate_ball import evaluate
p=Path('outputs/ball_training/run_resolution_fallback.py')
exec(compile(p.read_text().split('results={')[0],str(p),'exec'))
out=work/'recovery_007'
def compare_template(frames,name):
 cache=read(out/(name+'.json'))['cache']; index={r['source_frame']:r for r in cache}
 results={}
 for threshold in (.55,.7,.85):
  tracks=[RecentAssociation(),RecentAssociation()]; anchor=None; prev=None; template=None; age=0; rows=[]; labels=[]
  for n,image,label in frames():
   r=index[n]
   if r['cut']:
    for t in tracks:t.reset()
    anchor=prev=template=None;age=0
   observations=[t.update([c for c in r['candidates'][k] if c['strict']]) for t,k in zip(tracks,('960','1280'))]
   obs=next((o for o in observations if o['state']=='observed'),observations[0]); gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
   if obs['state']=='observed':
    x,y=obs['x'],obs['y']; box=obs['bbox']; radius=max(7,min(24,round(max(box[2]-box[0],box[3]-box[1])/2)+3))
    xi,yi=round(x),round(y); candidate=gray[max(0,yi-radius):yi+radius+1,max(0,xi-radius):xi+radius+1]
    if candidate.shape==(2*radius+1,2*radius+1) and candidate.std()>8:
     template=candidate.copy();prev=anchor;anchor=(x,y);age=0
    else:template=None
   elif template is not None and age<3:
    age+=1;h,w=gray.shape;tx,ty=anchor
    if prev:tx+=anchor[0]-prev[0];ty+=anchor[1]-prev[1]
    radius=65;hh,ww=template.shape
    left,top=max(0,round(tx-radius)),max(0,round(ty-radius));right,bottom=min(w,round(tx+radius)),min(h,round(ty+radius))
    area=gray[top:bottom,left:right]
    if area.shape[0]>=hh and area.shape[1]>=ww:
     response=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED);_,score,_,loc=cv2.minMaxLoc(response);x,y=loc
     masked=response.copy();masked[max(0,y-20):y+21,max(0,x-20):x+21]=-1
     if score>=threshold and score-float(masked.max())>.1:
      point=(left+x+ww/2,top+y+hh/2);prev,anchor=anchor,point
      obs=dict(state='observed',x=point[0],y=point[1],confidence=float(score),origin='template')
     else:template=None
   rows.append(dict(source_frame=n,**obs))
   if label:labels.append(label)
  score=evaluate(pd.DataFrame(rows),labels);results[str(threshold)]=score
  print(name,threshold,{k:score[k] for k in ('correct_centers','wrong_centers_on_visible_frames','missed_visible_frames','false_visible_on_not_visible_frames')},flush=True)
 return results
result={'soccer':compare_template(soccernet,'soccer'),'local':compare_template(local_frames,'local')}
pilot.write_json(out/'template.json',result)
