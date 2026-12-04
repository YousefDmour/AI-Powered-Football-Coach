"""Post-run diagnostic availability of current candidates; never ball recovery."""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PHASE=ROOT/'outputs/vision/ball_recovery_027'
BASE=ROOT/'outputs/vision/ball_head_026/validation/runs/sngs081/ball/ball_tracks.csv'
FILTERED=ROOT/'outputs/vision/ball_head_026/derived/sngs081/ball/ball_tracks.csv'
REFERENCE=ROOT/'outputs/vision/ball_head_026/validation/provider_reference/ball_reference.json'
POOLS=('raw_candidates','regular_candidates','closeup_candidates','off_pitch_candidates')
ROLES=('primary','fusion','auxiliary')
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def record(p):
 p=Path(p).resolve()
 with p.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
 return {'path':str(p),'sha256':h,'bytes':p.stat().st_size}
def csv_rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
 if len(rows)!=300 or [int(r['source_frame']) for r in rows]!=list(range(300)): raise ValueError('Expected fixed300frame source081 cache')
 return rows

def hit(candidate,center):
 box=candidate['bbox']
 if len(box)!=4 or any(not math.isfinite(float(x)) for x in box): raise ValueError('Invalid candidate box')
 x1,y1,x2,y2=map(float,box)
 if not x1<x2 or not y1<y2: raise ValueError('Invalid candidate geometry')
 return math.hypot((x1+x2)/2-center[0],(y1+y2)/2-center[1])<=20

def analyze(calls_path,output):
 output=Path(output).resolve()
 if output.exists(): raise FileExistsError(output)
 calls_path=Path(calls_path).resolve()
 receipt_path=calls_path.parent/'receipt.json'; receipt=read(receipt_path)
 if receipt['status']!='verified_observation_only' or receipt['ground_truth_coordinates_loaded'] or receipt['neural_selection_or_filter_policy_changed']:
  raise ValueError('Capture receipt is not verified observation-only evidence')
 for r in [*receipt['inputs'].values(), *receipt['artifacts'].values()]:
  if record(r['path'])['sha256']!=r['sha256']: raise ValueError('Capture input/artifact changed')
 if receipt['artifacts']['detector_calls.json']['sha256']!=record(calls_path)['sha256']:
  raise ValueError('Wrong detector call log')
 comparison=read(receipt['baseline_comparison']['path'])
 if record(receipt['baseline_comparison']['path'])['sha256']!=receipt['baseline_comparison']['sha256'] or not comparison['byte_identical']:
  raise ValueError('Baseline equivalence report is invalid')
 if record(BASE)['sha256']!=comparison['baseline']['sha256'] or record(comparison['actual']['path'])['sha256']!=comparison['actual']['sha256'] or BASE.read_bytes()!=Path(comparison['actual']['path']).read_bytes():
  raise ValueError('Baseline/actual selected CSV changed')
 index_path=calls_path.parent/'source_frame_index.json'
 if record(index_path)['sha256']!=receipt['artifacts']['source_frame_index.json']['sha256']: raise ValueError('Wrong local source-frame index')
 index=read(index_path); hashes={r['source_frame']:r['frame_bgr_sha256'] for r in index['frames']}
 if set(hashes)!=set(range(300)) or len(index['frames'])!=300 or len(set(hashes.values()))!=300: raise ValueError('Incomplete or ambiguous frame index')
 if record(REFERENCE)['sha256']!='2164fe275566cc1e14880cffc9a78ae25d5aad12725c7987d0f6c092ccc4a475': raise ValueError('Official reference changed')
 release=read(receipt['inputs']['sealed026_release']['path']); decision_record=release['records']['decision']
 if record(decision_record['path'])['sha256']!=decision_record['sha256']: raise ValueError('Sealed026decision changed')
 decision=read(decision_record['path']); sealed_filtered=next(r for r in decision['evidence'] if Path(r['path']).resolve()==FILTERED.resolve())
 if record(FILTERED)['sha256']!=sealed_filtered['sha256']: raise ValueError('Sealed026filtered CSV changed')
 payload=read(calls_path); calls=payload['calls']; baseline=csv_rows(BASE); filtered=csv_rows(FILTERED); reference=read(REFERENCE)
 expected=json.loads((BASE.with_name('summary.json')).read_text(encoding='utf-8'))['source_sha256']
 if reference['source_sha256']!=expected or index['metadata']['source']['sha256']!=expected: raise ValueError('Reference/source hash mismatch')
 centers={x['source_frame']:x['center'] for x in reference['frames'] if x['visibility']=='visible'}
 if set(centers)!=set(range(300)): raise ValueError('Expected300providerbboxcenters')
 byframe={n:[] for n in range(300)}
 for ordinal,call in enumerate(calls):
  n,emitted=call['source_frame'],call['emitted_at_frame']
  if type(n) is not int or type(emitted) is not int or not 0<=n<=emitted<300: raise ValueError('Invalid source/emission frame')
  if call['call_index']!=ordinal or not call['succeeded'] or call['model']['role'] not in ROLES: raise ValueError('Invalid/failed detector call')
  if call['deferred_history']!=(n<emitted): raise ValueError('Deferred flag mismatch')
  if call['frame_bgr_sha256']!=hashes.get(n) or call['model']!=receipt['models'].get(call['model']['path']): raise ValueError('Pixel/model binding mismatch')
  if call['crop'] is not None or call['detector_image_bgr_sha256']!=call['frame_bgr_sha256'] or call['detector_image_shape_hwc']!=index['metadata']['frame_shape_hwc']:
   raise ValueError('Fixed full-frame detector input mismatch')
  for key in POOLS:
   if not isinstance(call[key],list): raise ValueError('Invalid pool')
  if (not call['closeup_pool_requested'] and call['closeup_candidates']) or (not call['off_pitch_pool_requested'] and call['off_pitch_candidates']): raise ValueError('Unrequested optional pool has candidates')
  byframe[n].append(call)
 frame_reports=[]
 for n in range(300):
  center=centers[n]; grouped={'current':{},'deferred':{}}
  for timing in grouped:
   chosen=[c for c in byframe[n] if (c['emitted_at_frame']==n)==(timing=='current')]
   for role in ROLES:
    selected=[c for c in chosen if c['model']['role']==role]
    grouped[timing][role]={pool:[{'call_index':c['call_index'],'emitted_at_frame':c['emitted_at_frame'],'imgsz':c['imgsz'],'confidence':v['confidence'],'bbox':v['bbox']} for c in selected for v in c[pool] if hit(v,center)] for pool in POOLS}
  current=grouped['current']; deferred=grouped['deferred']
  frame_reports.append({'source_frame':n,'baseline_state':baseline[n]['state'],'filtered026_state':filtered[n]['state'],
    'current_raw_within20':any(current[role]['raw_candidates'] for role in ROLES),
    'current_regular_within20':any(current[role]['regular_candidates'] for role in ROLES),
    'current_optional_pool_within20':any(current[role][pool] for role in ROLES for pool in POOLS[2:]),
    'deferred_raw_within20':any(deferred[role]['raw_candidates'] for role in ROLES),
    'within20_candidate_records':grouped})
 summaries={}
 for name,statefield in [('baseline','baseline_state'),('filtered026','filtered026_state')]:
  missing=[x for x in frame_reports if x[statefield]!='observed']
  summaries[name]={'missing_frames':len(missing),
   'current_raw_within20_frames':[x['source_frame'] for x in missing if x['current_raw_within20']],
   'current_regular_within20_frames':[x['source_frame'] for x in missing if x['current_regular_within20']],
   'current_optional_pool_within20_frames':[x['source_frame'] for x in missing if x['current_optional_pool_within20']],
   'no_current_raw_within20_frames':[x['source_frame'] for x in missing if not x['current_raw_within20']],
   'only_deferred_raw_within20_frames':[x['source_frame'] for x in missing if not x['current_raw_within20'] and x['deferred_raw_within20']]}
  for role in ROLES:
   summaries[name][role+'_current_raw_within20_frames']=[x['source_frame'] for x in missing if x['within20_candidate_records']['current'][role]['raw_candidates']]
 report={'schema':'current_candidate_availability_after_telemetry027','generated_at':datetime.now(timezone.utc).isoformat(),
  'source_id':'sngs081','source_sha256':expected,'reference_role':'Already exposed official provider center diagnosis; not a new holdout',
  'metric':'Candidate bbox center within20pixels; an oracle availability diagnostic, not a selected prediction',
  'total_detector_calls':len(calls),'calls_by_role':dict(Counter(c['model']['role'] for c in calls)),
  'deferred_detector_calls':sum(c['deferred_history'] for c in calls),'summary':summaries,'frames':frame_reports,
  'recovery_policy_implemented':False,'new_ball_points_selected':0,
  'limits':['Reference centers are opened only in this separate post-run analyzer, never by the capture CLI.','A near-reference raw candidate does not prove ball identity or indicate it can be selected safely.','Raw pools describe detections above the unchanged detector confidence threshold at actual invoked scales.','Deferred measurements are excluded from current-frame availability.','Unrequested optional pools are not negative detector evidence.','No new independent accuracy or recovery gain is claimed.'],
  'evidence':{k:record(p) for k,p in {'capture_receipt':receipt_path,'capture_log':calls_path,'source_frame_index':index_path,'sealed026_release':receipt['inputs']['sealed026_release']['path'],'sealed026_decision':decision_record['path'],'baseline_csv':BASE,'filtered026_csv':FILTERED,'official_reference':REFERENCE,'analyzer_code':__file__}.items()}}
 for original in report['evidence'].values():
  if record(original['path'])['sha256']!=original['sha256']: raise ValueError('Analysis input changed during run')
 output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
 print(json.dumps({'output':str(output),'detector_calls':len(calls),'missing':{k:{'frames':v['missing_frames'],'current_raw_within20':len(v['current_raw_within20_frames']),'current_regular_within20':len(v['current_regular_within20_frames']),'no_current_raw_within20':len(v['no_current_raw_within20_frames'])} for k,v in summaries.items()}}))
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--calls',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); analyze(a.calls,a.output)
