"""Convert the frozen reserved GSR026 window to official ball references.

Run only after the root has confirmed FINAL026V2 and authorized GT opening.
The freeze file and SHA are mandatory. No model outputs are read.
Missing GT is uncertain, never an inferred absence.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from datetime import datetime,timezone
import argparse,hashlib,json,math,re,zipfile
from pathlib import Path
from experiments.ball import soccernet_source as remote

REV='3cc710eb6d53a23350a3d2863311c1c0a2e645d7'
URL=f'https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/{REV}/valid.zip'
SIZE=11169497921

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_new(path,obj):
 with Path(path).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def finite(v):return not isinstance(v,bool) and isinstance(v,(int,float)) and math.isfinite(v)
def sid(v):
 if isinstance(v,bool) or not isinstance(v,(int,str)):raise ValueError('Invalid provider image identifier')
 return str(v)
def convert(payload,source):
 """Pure conversion; its caller controls the authorized provider payload open."""
 if not isinstance(payload,dict) or not all(isinstance(payload.get(k),list) for k in ('images','annotations','categories')):raise ValueError('Unsupported GSR schema')
 categories={str(c['id']):str(c.get('name','')).lower() for c in payload['categories'] if isinstance(c,dict) and 'id' in c}
 images={};frames={};duplicates=set()
 for im in payload['images']:
  if not isinstance(im,dict) or 'image_id' not in im:continue
  match=re.fullmatch(r'(\d{6})\.jpg',str(im.get('file_name','')))
  if not match:continue
  n=int(match[1])-1
  if not 0<=n<source['count']:continue
  key=sid(im['image_id'])
  if key in images or n in frames:duplicates.add(n)
  images[key]=n;frames[n]=im
 balls=defaultdict(list);ball_total=0;unmapped=0;contradictions=[]
 for a in payload['annotations']:
  if not isinstance(a,dict) or a.get('supercategory')!='object':continue
  attrs=a.get('attributes') or {};role=str(attrs.get('role','')).lower()
  name=categories.get(str(a.get('category_id')),'')
  if role!='ball' and name!='ball':continue
  ball_total+=1
  if name=='ball' and role not in ('','ball'):contradictions.append(str(a.get('id')))
  if 'image_id' not in a or sid(a['image_id']) not in images:unmapped+=1;continue
  balls[images[sid(a['image_id'])]].append(a)
 if not ball_total:raise ValueError('Provider payload has no ball annotations; no reference output created')
 rows=[];reasons=Counter();evidence=[]
 for n in range(source['count']):
  im=frames.get(n);annotations=balls.get(n,[]);reason=None;center=None;ann=None
  if n in duplicates:reason='duplicate_image_mapping'
  elif im is None:reason='missing_image_mapping'
  elif im.get('is_labeled') is not True:reason='image_not_explicitly_labeled'
  elif im.get('width',source['width'])!=source['width'] or im.get('height',source['height'])!=source['height']:reason='image_dimensions_mismatch'
  elif len(annotations)!=1:reason='missing_ball_annotation' if not annotations else 'multiple_ball_annotations'
  else:
   ann=annotations[0];box=ann.get('bbox_image') or {};attrs=ann.get('attributes') or {}
   values=[box.get(k) for k in ('x_center','y_center','w','h')]
   if str(ann.get('id')) in contradictions:reason='ball_category_role_conflict'
   elif not all(finite(v) for v in values) or values[2]<=0 or values[3]<=0:reason='invalid_ball_bbox'
   elif not (0<=values[0]<source['width'] and 0<=values[1]<source['height']):reason='ball_center_outside_image'
   elif attrs.get('occluded') is True or attrs.get('is_occluded') is True or str(attrs.get('visibility','')).lower() in ('occluded','invisible','not_visible','uncertain'):reason='explicit_ball_not_visible'
   else:center=[float(values[0]),float(values[1])];reason='single_valid_provider_ball_center'
  visible=center is not None;reasons[reason]+=1
  rows.append(dict(source_frame=n,visibility='visible' if visible else 'uncertain',center=center))
  evidence.append(dict(source_frame=n,provider_image_id=im.get('image_id') if im else None,provider_annotation_id=ann.get('id') if ann else None,provider_track_id=ann.get('track_id') if ann else None,reason=reason))
 audit=dict(schema='gsr_ball_reference_conversion026',source_id=source['id'],provider_info=payload.get('info'),provider_categories=payload['categories'],mapped_source_frames=len(frames),provider_ball_annotation_count=ball_total,ball_annotations_unmapped_or_outside_window=unmapped,duplicate_source_image_mappings=sorted(duplicates),category_role_conflicts=contradictions,visibility_counts=dict(Counter(r['visibility'] for r in rows)),reason_counts=dict(reasons),frame_evidence=evidence,missing_policy='Missing, unlabeled, invalid, multiple or explicitly occluded ball annotations map to uncertain. No absence is inferred. Centers are official bbox_image.x_center/y_center, never model predictions.')
 return dict(source_sha256=source['source_sha256'],frames=rows),audit

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source-plan',type=Path,required=True);ap.add_argument('--freeze-file',type=Path,required=True);ap.add_argument('--freeze-sha256',required=True);ap.add_argument('--authorized-final026v2',action='store_true',required=True)
 args=ap.parse_args()
 if sha(args.freeze_file)!=args.freeze_sha256:raise ValueError('Frozen candidate file hash mismatch')
 base=args.source_plan.resolve().parent;plan=json.loads(args.source_plan.read_text());sources=plan['sources']
 if len(sources)!=1 or sources[0]['id']!='sngs081' or sources[0]['count']!=300:raise ValueError('Only fixed reserved026081 source is supported')
 source=sources[0]
 if sha(source['video'])!=source['source_sha256']:raise ValueError('Source video hash mismatch')
 meta=json.loads((base/'zip_member_metadata.json').read_text());members=meta['gt_member_metadata']
 if len(members)!=1 or members[0]['filename']!='SNGS-081/Labels-GameState.json' or meta['archive_url']!=URL:raise ValueError('Exact pinned official GT member required')
 member=members[0]
 if member['compress_size']>5_000_000 or member['file_size']>30_000_000:raise ValueError('Bounded GT budget exceeded')
 dest=base.parent/'provider_reference';dest.mkdir(exist_ok=True)
 if (dest/'ball_reference.json').exists() or (dest/'conversion_audit.json').exists():raise FileExistsError('Preserve completed references')
 payload_path=dest/'Labels-GameState.json'
 info=zipfile.ZipInfo(member['filename'])
 for k in ('header_offset','compress_type','compress_size','file_size','CRC'):setattr(info,k,member[k])
 if not payload_path.exists():
  remote.URL_ROOT=URL.rsplit('/',1)[0];remote.SIZES['valid']=SIZE
  raw=remote.load_entry('valid',info)
  with payload_path.open('xb') as f:f.write(raw)
 raw=payload_path.read_bytes()
 if len(raw)!=member['file_size'] or remote.zlib.crc32(raw)!=member['CRC']:raise ValueError('Official GT ZIP CRC mismatch')
 payload=json.loads(raw);reference,audit=convert(payload,source)
 audit.update(created_at=datetime.now(timezone.utc).isoformat(),official_dataset='SoccerNet/SN-GSR-2024',official_revision=REV,official_gt_member=member['filename'],provider_gt_sha256=sha(payload_path),provider_gt_zip_crc32=f"{member['CRC']:08x}",provider_gt_compressed_bytes=member['compress_size'],source_plan_sha256=sha(args.source_plan),freeze_file=str(args.freeze_file.resolve()),freeze_file_sha256=sha(args.freeze_file),gt_opened_after_final026v2_authorization=True)
 write_new(dest/'ball_reference.json',reference);audit['ball_reference_sha256']=sha(dest/'ball_reference.json');write_new(dest/'conversion_audit.json',audit)
 print('PROVIDER_REFERENCE_READY',str((dest/'ball_reference.json').resolve()),audit['visibility_counts'],audit['reason_counts'],audit['ball_reference_sha256'],flush=True)
if __name__=='__main__':main()
