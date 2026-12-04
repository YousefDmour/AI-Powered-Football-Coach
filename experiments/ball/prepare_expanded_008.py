"""Expand training from provider labels in games 4/6; exclude all evaluation games."""
import concurrent.futures,json,hashlib,shutil
from pathlib import Path
from . import prepare_multigame_002 as source
from .run_ball_pilot import ROOT,WORK,read_json,write_json,digest
import cv2,numpy as np,yaml
source.Path=Path
out=WORK/'pilot_008_expanded';out.mkdir(exist_ok=True)
dev=out/'development';previous=WORK/'pilot_006_reviewed/development'
for split in ('train','val'):
 for kind in ('images','labels'):
  dest=dev/kind/split;dest.mkdir(parents=True,exist_ok=True)
  for path in (previous/kind/split).iterdir():
   if path.is_file():shutil.copy2(path,dest/path.name)
index,rows=source.catalog('train')
print('catalog ready',len(rows),flush=True)
plans=[]
for game in ('4','6'):
 selected=[r for r in rows if r['game']==game]
 plans.extend(source.make_plan(selected,{'train':index},'train',70,12))
size=sum(entry.compress_size+1024 for entry,row in plans)
if size>800_000_000:raise ValueError('Unexpected download size')
print('planned',len(plans),round(size/1e6),'MB',flush=True)
existing={digest(p) for split in ('train','val') for p in (dev/'images'/split).glob('*.jpg')}

def fetch(pair):
 entry,row=pair;dest=dev/'images/train'/f"expanded_{row['id']}.jpg"
 data=dest.read_bytes() if dest.exists() else source.load_entry('train',entry)
 sha=hashlib.sha256(data).hexdigest()
 if sha in existing:return None
 im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
 if im is None or im.shape[:2]!=(row['height'],row['width']):raise ValueError(row['id'])
 dest.write_bytes(data);w,h=row['width'],row['height']
 lines=[f'0 {(x+X)/2/w:.8f} {(y+Y)/2/h:.8f} {(X-x)/w:.8f} {(Y-y)/h:.8f}\n' for x,y,X,Y in row['bboxes']]
 (dev/'labels/train'/f"expanded_{row['id']}.txt").write_text(''.join(lines))
 return {**row,'source_image':row['image'],'image':str(dest.relative_to(dev)).replace('\\','/'),'sha256':sha}
records=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 for i,row in enumerate(pool.map(fetch,plans),1):
  if row:records.append(row)
  if i%50==0:print('downloaded',i,flush=True)
write_json(out/'expansion.json',dict(dataset=source.DATASET,revision=source.REVISION,train_games=['4','6'],new_images=len(records),frames=records,annotation_policy='Provider boxes only; missing labels never converted to negative examples. No test footage used.'))
(dev/'data.yaml').write_text(yaml.safe_dump(dict(path=str(dev.resolve()),train='images/train',val='images/val',names={0:'ball'})))
print('ready',len(list((dev/'images/train').glob('*.jpg'))),'train images',flush=True)
