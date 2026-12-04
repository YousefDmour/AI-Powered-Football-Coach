"""Test same-frame multi-scale agreement for isolated reacquisitions."""
import math,json
from pathlib import Path
import pandas as pd
from vision.ball_tracking import RecentAssociation,center
from vision.evaluate_ball import evaluate

def agreed_candidate(primary,secondary):
 def strongest(cs):
  good=sorted([c for c in cs if c['confidence']>=.5 and not c['near_person']],key=lambda c:c['confidence'],reverse=True)
  if not good:return None
  top=good[0]
  if any(c['confidence']>=top['confidence']-.15 and math.dist(center(c['bbox']),center(top['bbox']))>20 for c in good[1:]):return None
  return top
 a,b=strongest(primary),strongest(secondary)
 return a if a and b and math.dist(center(a['bbox']),center(b['bbox']))<=8 else None

def score(cache,labels):
 tracks=[RecentAssociation(),RecentAssociation()];rows=[]
 for r in cache:
  if r['cut']:
   for t in tracks:t.reset()
  cs=r['candidates']
  if isinstance(cs,dict):cs=[[c for c in cs[k] if c['strict']] for k in ('960','1280')]
  obs=[t.update(c) for t,c in zip(tracks,cs[:2])];o=next((o for o in obs if o['state']=='observed'),obs[0]);candidate=agreed_candidate(cs[0],cs[1])
  if o['state']!='observed' and candidate:
   x,y=center(candidate['bbox']);o=dict(state='observed',x=x,y=y,confidence=candidate['confidence'])
  rows.append(dict(source_frame=r['source_frame'],**o))
 return evaluate(pd.DataFrame(rows),labels)
if __name__=='__main__':
 from experiments.ball.run_grass_filter_001 import load_data
 root=Path('outputs/ball_training/recovery_007');d=json.loads((root/'medium_cached.json').read_text());results={}
 for name,ds in d['datasets'].items():results[name]=score(ds['cache'],[r['label'] for r in ds['cache'] if r['label']])
 regression=json.loads((root/'regression_medium.json').read_text())
 for dataset in ('cone_holdout_001','continuous_002'):
  for clip in load_data(root.parent/dataset)['clips']:
   labels=[dict(source_frame=r['source_frame'],visibility=r['visibility'],center=center(r['bbox']) if r['visibility']=='visible' else None) for r in clip['frames']]
   results[clip['sequence']]=score(regression[clip['sequence']]['cache'],labels)
 for name,s in results.items():print(name,{k:s[k] for k in ('correct_centers','wrong_centers_on_visible_frames','missed_visible_frames','false_visible_on_not_visible_frames')})
 (root/'cross_scale_medium.json').write_text(json.dumps(results,indent=2))
