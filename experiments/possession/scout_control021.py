"""CPU-only raw-footage scouting; never reads model outputs or ball labels."""
import argparse,hashlib,json,time
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[2]

def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def scout(output):
 output=Path(output)
 if output.exists():raise FileExistsError('Preserve previous source scout')
 output.mkdir(parents=True);cv2.setNumThreads(2);reports=[]
 for name in ('match','sample'):
  source=ROOT/f'data/videos/{name}.mp4';cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));step=max(1,round(fps/2));frames=[];previous=None;cuts=[];overview=[];started=time.perf_counter()
  for n in range(count):
   if not cap.grab():raise ValueError('Source ended unexpectedly')
   if n%step:continue
   ok,image=cap.retrieve()
   if not ok:raise ValueError('Source decode failed')
   small=cv2.resize(image,(160,90));hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV);hist=cv2.calcHist([hsv],[0,1],None,[24,16],[0,180,0,256]);cv2.normalize(hist,hist)
   green=((hsv[:,:,0]>=35)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>=45)&(hsv[:,:,2]>=35)).mean()
   distance=float(cv2.compareHist(previous,hist,cv2.HISTCMP_BHATTACHARYYA)) if previous is not None else None
   if distance is not None and distance>.55:cuts.append(n)
   frames.append(dict(frame=n,second=n/fps,green_fraction=float(green),histogram_distance=distance));previous=hist
   if n%max(1,round(5*fps))==0:
    card=cv2.copyMakeBorder(cv2.resize(image,(320,180)),24,0,0,0,cv2.BORDER_CONSTANT,value=(20,25,30));cv2.putText(card,f'{name} {n/fps:.1f}s  frame{n}',(6,16),0,.44,(245,245,245),1,cv2.LINE_AA);overview.append(card)
  cap.release();columns=5
  while len(overview)%columns:overview.append(np.zeros_like(overview[0]))
  sheet=np.vstack([np.hstack(overview[i:i+columns]) for i in range(0,len(overview),columns)]);cv2.imwrite(str(output/f'{name}_overview.jpg'),sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
  bounds=[0,*cuts,count];runs=[dict(start_frame=a,end_frame=b-1,start_second=a/fps,duration_seconds=(b-a)/fps) for a,b in zip(bounds,bounds[1:])]
  reports.append(dict(source=str(source),source_sha256=sha(source),fps=fps,frames=count,seconds=count/fps,cpu_seconds=time.perf_counter()-started,sample_step=step,histogram_threshold=.55,scene_cut_candidates=cuts,runs=sorted(runs,key=lambda r:-r['duration_seconds']),samples=frames,warning='Coarse histogram cuts are proposals only; visual confirmation required. Highlights and replays are not continuous play.'))
  print(name,'done',len(frames),'samples','longest',max(r['duration_seconds'] for r in runs),flush=True)
 (output/'local_scout.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);scout(p.parse_args().output)
