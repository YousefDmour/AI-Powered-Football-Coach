"""Explicit unknown-only028 recovery from source-bound current detector calls."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,time
from collections import Counter,defaultdict
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'outputs/vision/ball_acceptance_028/protocol_v1.json'
PROTOCOL_SHA256='de14dd8616587153243d4ed52a9646f9944fe5b9c9c4ab3a1342a915a43d6420'
PROFILE='anchored_current_pair028_v1'
HEAD_FILTER_SHA256='89f26df2ca18d4948e0492ac9a79a64440d2b67ac754ec2ea92afadbd486a942'
HEAD_FREEZE_SHA256='3d1ddbb74bbeefdd968bb66469e1a6f06d515cf86f5a4c9413780fcce9162acb'
def digest(p):
 with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def record(p):
 p=Path(p).resolve(); return {'path':str(p),'sha256':digest(p),'bytes':p.stat().st_size}
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v): Path(p).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
def check(records):
 for r in records:
  if digest(r['path'])!=r['sha256']: raise ValueError('Input/model/code SHA256 mismatch: '+r['path'])
def number(v,name):
 if isinstance(v,bool): raise ValueError('Invalid '+name)
 try: n=float(v)
 except (ValueError,TypeError,OverflowError) as e: raise ValueError('Invalid '+name) from e
 if not math.isfinite(n): raise ValueError('Invalid '+name)
 return n
def integer(v,name):
 n=number(v,name)
 if n<0 or not n.is_integer(): raise ValueError('Invalid '+name)
 return int(n)
def table(p,required):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:
  reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
 if not fields or len(fields)!=len(set(fields)) or not set(required)<=set(fields): raise ValueError('Invalid CSV header')
 if any(None in r or any(x is None for x in r.values()) for r in rows): raise ValueError('Malformed CSV')
 return fields,rows
def frozen(path,sha):
 if digest(PROTOCOL)!=PROTOCOL_SHA256 or digest(path)!=sha: raise ValueError('Protocol/freeze SHA256 mismatch')
 f=read(path)
 from vision.anchored_candidate_recovery028 import AnchoredCandidateRecovery
 if f.get('schema')!='FINAL028V1' or f.get('no_inference_authorized') is True: raise ValueError('A final028candidate freeze is required')
 if f.get('candidate_profile')!=json.loads(json.dumps(AnchoredCandidateRecovery.profile())): raise ValueError('Candidate implementation/profile differs from freeze')
 records=[record(PROTOCOL),record(path)]
 for key in ('files','models'):
  group=f[key]; values=group.values() if isinstance(group,dict) else group
  records.extend(values)
 check(records)
 pins={str(Path(r['path']).resolve()):r['sha256'] for r in records}
 required=[PROTOCOL,*[ROOT/n for n in ('vision/recover_candidates028.py','vision/anchored_candidate_recovery028.py','vision/filter_ball_heads.py','vision/head_attachment.py','vision/head_pose_guard.py','vision/control_context.py','vision/evaluate_control_review.py','experiments/ball/capture_candidate_flow027.py','project_paths.py')]]
 for item in required:
  if pins.get(str(item.resolve()))!=digest(item): raise ValueError('Candidate freeze omits recovery dependency: '+str(item))
 return f,records

def prepare(players_csv,ball_csv,calls_path,freeze_path,freeze_sha256):
 players_csv,ball_csv,calls_path=map(lambda p:Path(p).resolve(),(players_csv,ball_csv,calls_path))
 freeze,bindings=frozen(freeze_path,freeze_sha256)
 inputs={name:record(p) for name,p in {'players_csv':players_csv,'player_summary':players_csv.with_name('summary.json'),
  'filtered_ball_csv':ball_csv,'filtered_ball_summary':ball_csv.with_name('summary.json'),
  'capture_log':calls_path,'capture_receipt':calls_path.parent/'receipt.json','source_frame_index':calls_path.parent/'source_frame_index.json','adapter':__file__}.items()}
 bindings.extend(inputs.values()); people=read(inputs['player_summary']['path']); summary=read(inputs['filtered_ball_summary']['path'])
 if summary.get('postprocess',{}).get('profile_name')!='accepted_research026_current_pose_cache_postprocess': raise ValueError('Expected filtered026 baseline')
 if summary.get('candidate_recovery028') or summary.get('postprocess',{}).get('profile_name')==PROFILE: raise ValueError('Recovery already applied')
 from vision.head_pose_guard import HeadPoseGuard
 hp=summary['postprocess']
 if hp.get('profile')!=json.loads(json.dumps(HeadPoseGuard.profile())) or hp.get('code',{}).get('sha256')!=HEAD_FILTER_SHA256 or Path(hp['code']['path']).resolve()!=(ROOT/'vision/filter_ball_heads.py').resolve() or hp.get('candidate_freeze',{}).get('sha256')!=HEAD_FREEZE_SHA256: raise ValueError('Filtered026policy provenance mismatch')
 bindings.extend([hp['code'],hp['candidate_freeze']]); bindings.extend(hp['input_files'].values())
 if hp['input_files']['players_csv']['sha256']!=inputs['players_csv']['sha256'] or hp['input_files']['players_summary']['sha256']!=inputs['player_summary']['sha256']: raise ValueError('Head filter player lineage mismatch')
 if summary.get('ball_tracks_sha256')!=inputs['filtered_ball_csv']['sha256']: raise ValueError('Filtered ball CSV hash mismatch')
 if Path(summary['cached_players_csv']).resolve()!=players_csv or summary.get('cached_players_sha256')!=inputs['players_csv']['sha256']: raise ValueError('Player cache binding mismatch')
 start=integer(summary['source_start_frame'],'start'); count=integer(summary['processed_frames'],'count'); fps=number(summary['source_fps'],'fps')
 if count<1 or fps<=0 or type(people.get('stride')) is not int or people.get('stride')!=1: raise ValueError('Unsupported window/FPS/stride')
 source=record(summary['source']); bindings.append(source)
 for s in (people,summary):
  if type(s.get('source_start_frame')) is not int or type(s.get('processed_frames')) is not int or type(s.get('source_fps')) not in (int,float): raise ValueError('Source metadata must use JSON numeric values')
  if (Path(s['source']).resolve()!=Path(source['path']) or s.get('source_sha256')!=source['sha256'] or s.get('source_start_frame')!=start or s.get('processed_frames')!=count or s.get('source_fps')!=fps): raise ValueError('Source/window mismatch')
 from vision.evaluate_control_review import _models
 models=_models(people,summary); bindings.extend(models)
 approved={str(Path(r['path']).resolve()):r['sha256'] for group in (freeze['files'],freeze['models']) for r in group.values()}
 for model in models:
  if approved.get(str(Path(model['path']).resolve()))!=model['sha256']: raise ValueError('Baseline model/config is not in candidate freeze')
 receipt=read(inputs['capture_receipt']['path'])
 if receipt.get('status') not in ('verified_observation_only','verified_measurements028') or receipt.get('ground_truth_coordinates_loaded') is not False or receipt.get('detect_callable_restored') is not True: raise ValueError('Unverified candidate capture')
 if receipt.get('neural_selection_or_filter_policy_changed') is not False: raise ValueError('Capture modified baseline policy')
 bindings.extend(receipt['inputs'].values()); bindings.extend(receipt['artifacts'].values())
 frozen_files={str(Path(r['path']).resolve()):r['sha256'] for r in freeze['files'].values()}
 if receipt['status']=='verified_measurements028':
  if receipt['inputs']['candidate_freeze']['sha256']!=freeze_sha256 or Path(receipt['inputs']['candidate_freeze']['path']).resolve()!=Path(freeze_path).resolve(): raise ValueError('Measurements used a different candidate freeze')
 else:
  generator=receipt['inputs']['capture_module']
  if Path(generator['path']).resolve()!=(ROOT/'experiments/ball/capture_candidate_flow027.py').resolve() or frozen_files.get(str(Path(generator['path']).resolve()))!=generator['sha256']: raise ValueError('Unapproved capture generator')
 for name in ('detector_calls.json','source_frame_index.json'):
  expected=receipt['artifacts'][name]
  if digest(calls_path.parent/name)!=expected['sha256']: raise ValueError('Wrong local capture artifact')
 if inputs['capture_log']['sha256']!=receipt['artifacts']['detector_calls.json']['sha256']: raise ValueError('Unbound detector-calls argument')
 index=read(inputs['source_frame_index']['path']); meta=index['metadata']; frame_hashes={r['source_frame']:r['frame_bgr_sha256'] for r in index['frames']}
 if (meta['source']['sha256']!=source['sha256'] or Path(meta['source']['path']).resolve()!=Path(source['path']) or meta['source_start_frame']!=start or meta['processed_frames']!=count or meta['source_fps']!=fps or set(frame_hashes)!=set(range(start,start+count)) or len(frame_hashes)!=len(index['frames']) or len(set(frame_hashes.values()))!=count): raise ValueError('Capture source/index mismatch')
 from experiments.ball.capture_candidate_flow027 import build_frame_index
 actual_index=build_frame_index(source['path'],start,count,expected_source_sha256=source['sha256'],expected_fps=fps)
 if dict(actual_index)!={h:n for n,h in frame_hashes.items()} or actual_index.metadata['frame_shape_hwc']!=meta['frame_shape_hwc']: raise ValueError('Recorded frame pixels differ from original source')
 height,width,channels=meta['frame_shape_hwc']
 if channels!=3 or min(height,width)<2: raise ValueError('Invalid capture geometry')
 payload=read(calls_path); current=defaultdict(dict); inventory=receipt['models']
 if payload.get('schema')!='actual_detector_call_flow027' or payload.get('model_inventory')!=inventory: raise ValueError('Capture log schema/inventory mismatch')
 expected_models={'primary':(summary['model'],summary['model_sha256']),'fusion':(summary['fusion_model'],summary['fusion_model_sha256']),'auxiliary':(summary['additional_recovery']['model'],summary['additional_recovery']['model_sha256'])}
 if len(inventory)!=3 or {r.get('role') for r in inventory.values()}!=set(expected_models): raise ValueError('Unexpected captured model inventory')
 for path,r in inventory.items():
  expected_path,expected_sha=expected_models[r['role']]
  if Path(path).resolve()!=Path(expected_path).resolve() or r['sha256']!=expected_sha: raise ValueError('Captured model differs from filtered baseline')
  bindings.append(r)
 raw_input=summary['upstream']['input_files']['ball_csv']; bindings.append(raw_input)
 raw_summary=read(hp['input_files']['ball_summary']['path'])
 if Path(raw_summary['cached_players_csv']).resolve()!=players_csv or (raw_summary.get('cached_players_sha256') is not None and raw_summary['cached_players_sha256']!=inputs['players_csv']['sha256']): raise ValueError('Raw ball/person cache mismatch')
 for key in ('source','source_sha256','source_start_frame','processed_frames','source_fps','model','model_sha256','fusion_model','fusion_model_sha256'):
  if raw_summary.get(key)!=summary.get(key): raise ValueError('Raw/filtered metadata lineage mismatch')
 if raw_input['sha256']!=receipt['artifacts']['ball_tracks.csv']['sha256']: raise ValueError('Filtered baseline differs from captured raw ball stream')
 for ordinal,c in enumerate(payload['calls']):
  n=integer(c['source_frame'],'call source'); emitted=integer(c['emitted_at_frame'],'call emission')
  if (type(c['call_index']) is not int or c['call_index']!=ordinal or c['succeeded'] is not True or type(c['deferred_history']) is not bool or not start<=n<=emitted<start+count or c['deferred_history']!=(n<emitted) or c['frame_bgr_sha256']!=frame_hashes[n] or c['model']!=inventory.get(c['model']['path'])): raise ValueError('Candidate frame/model binding mismatch')
  if c['crop'] is not None or c['detector_image_bgr_sha256']!=c['frame_bgr_sha256'] or c['detector_image_shape_hwc']!=meta['frame_shape_hwc']: raise ValueError('Expected original full-frame detector input')
  if c['model']['role']=='primary' and emitted!=n: raise ValueError('Deferred primary calls are not allowed')
  if c['model']['role']=='primary' and emitted==n:
   if type(c['ball_class']) is not int or c['ball_class']!=0 or c['edge_guard'] is not True: raise ValueError('Unsupported primary detector settings')
   scale=integer(c['imgsz'],'scale')
   if scale not in (960,1280) or scale in current[n]: raise ValueError('Duplicate/unsupported primary scale')
   candidates=deepcopy(c['regular_candidates'])
   raw_members={(tuple(r['bbox']),r['confidence']) for r in c['raw_candidates']}
   for candidate in candidates:
    box=candidate['bbox']; confidence=number(candidate['confidence'],'candidate confidence')
    if len(box)!=4 or not 0<=confidence<=1: raise ValueError('Invalid candidate')
    if (tuple(box),candidate['confidence']) not in raw_members: raise ValueError('Regular candidate was not a raw detector box')
    a,b,x,y=[number(v,'candidate box') for v in box]
    if not 0<=a<x<=width or not 0<=b<y<=height: raise ValueError('Invalid current candidate geometry')
   current[n][scale]=candidates
 if any(set(current[n])!={960,1280} for n in range(start,start+count)): raise ValueError('Incomplete current primary scale inventory')
 fields,balls=table(ball_csv,('source_frame','time_seconds','state','x','y','confidence','head_filter_applied','head_filter_reason'))
 if {'candidate_recovery028_applied','candidate_recovery028_reason'}&set(fields): raise ValueError('Input already contains028columns')
 if len(balls)!=count: raise ValueError('Wrong ball row count')
 raw_fields,raw_rows=table(raw_input['path'],('source_frame','state','x','y','confidence'))
 if len(raw_rows)!=count or fields!=raw_fields+['head_filter_applied','head_filter_reason']: raise ValueError('Head filtered CSV shape mismatch')
 for raw,filtered in zip(raw_rows,balls):
  expected=dict(raw)
  if filtered['head_filter_applied']=='1':
   if raw['state']!='observed': raise ValueError('Head filter removed a non-observation')
   expected['state']='unknown'
   for key in ('x','y','confidence','bbox'):
    if key in expected: expected[key]=''
  if any(filtered[k]!=expected[k] for k in raw_fields): raise ValueError('Filtered baseline modified an original observation')
 observations={}
 for offset,row in enumerate(balls):
  n=integer(row['source_frame'],'ball source')
  if n!=start+offset or abs(number(row['time_seconds'],'ball time')-n/fps)>1e-6 or row['state'] not in ('observed','unknown','pending') or row['head_filter_applied'] not in ('0','1'): raise ValueError('Invalid ball row ordering/state/time')
  observation=dict(row)
  if row['state']=='observed':
   for k in ('x','y','confidence'): observation[k]=number(row[k],'ball '+k)
   if not (0<=observation['x']<=width and 0<=observation['y']<=height and 0<=observation['confidence']<=1): raise ValueError('Invalid observed point')
  else:
   if row['x'] or row['y'] or row['confidence']: raise ValueError('Unobserved row contains coordinates')
   observation.update(x=None,y=None,confidence=None)
  if row['head_filter_applied']=='1' and (row['state']!='unknown' or row['head_filter_reason']!='persistent_anatomical_head_attachment_suspect'): raise ValueError('Invalid026headveto')
  if 'bbox' in row: observation['bbox']=json.loads(row['bbox']) if row['bbox'] else None
  observations[n]=observation
 _,person_rows=table(players_csv,('source_frame','time_seconds','track_id','x1','y1','x2','y2')); groups=defaultdict(list); previous=start
 for row in person_rows:
  n=integer(row['source_frame'],'person frame')
  if not start<=n<start+count or n<previous or abs(number(row['time_seconds'],'person time')-n/fps)>1e-6: raise ValueError('Invalid person frame/time')
  previous=n; person=dict(row)
  for k in ('x1','y1','x2','y2'): person[k]=number(row[k],'person '+k)
  if not (0<=person['x1']<person['x2']<=width and 0<=person['y1']<person['y2']<=height): raise ValueError('Invalid person box')
  groups[n].append(person)
 cuts=set()
 for value in [*summary.get('scene_cuts',[]),*people.get('scene_cuts',[])]:
  cut=integer(value,'cut')
  if not start<=cut<start+count: raise ValueError('Cut outside window')
  cuts.add(cut)
 check(bindings)
 return dict(inputs=inputs,bindings=bindings,summary=summary,people=people,source=source,start=start,count=count,fps=fps,fields=fields,rows=balls,observations=observations,persons=groups,current=current,cuts=cuts,freeze=freeze)

def run(players_csv,ball_csv,calls_path,output,freeze_path,freeze_sha256,*,skip_context=False,context_builder=None):
 output=Path(output).resolve()
 if output.exists(): raise FileExistsError(output)
 started=time.perf_counter(); data=prepare(players_csv,ball_csv,calls_path,freeze_path,freeze_sha256)
 from vision.anchored_candidate_recovery028 import AnchoredCandidateRecovery
 policy=AnchoredCandidateRecovery(data['fps']); rows=[]; diagnostics=[]; changes=[]
 for original in data['rows']:
  n=int(original['source_frame']); baseline=data['observations'][n]
  selected=policy.update(n,baseline,data['current'][n][960],data['current'][n][1280],data['persons'].get(n,[]),cut=n in data['cuts'],head_veto=original['head_filter_applied']=='1')
  after=dict(original,candidate_recovery028_applied='0',candidate_recovery028_reason='')
  if policy.last['applied']:
   if original['state']=='observed' or original['head_filter_applied']=='1': raise AssertionError('Protected baseline point was modified')
   if selected['state']!='observed' or selected.get('origin')!='anchored_current_pair028': raise AssertionError('Invalid recovery result')
   after.update(state='observed',x=selected['x'],y=selected['y'],confidence=selected['confidence'])
   if 'origin' in after: after['origin']=selected['origin']
   if 'bbox' in after: after['bbox']=json.dumps(selected['bbox'])
   after.update(candidate_recovery028_applied='1',candidate_recovery028_reason='anchored_current_primary_pair')
   changes.append(dict(source_frame=n,before=dict(original),after=dict(after),evidence=deepcopy(policy.last)))
  elif selected is not baseline:
   raise AssertionError('An abstention must preserve the original observation object')
  diagnostics.append(dict(deepcopy(policy.last),source_frame=n)); rows.append(after)
 check(data['bindings']); frozen(freeze_path,freeze_sha256)
 output.mkdir(parents=True,exist_ok=False)
 csv_path=output/'ball_tracks.csv'; fields=data['fields']+['candidate_recovery028_applied','candidate_recovery028_reason']
 with csv_path.open('w',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 summary=deepcopy(data['summary'])
 historical={k:summary.pop(k) for k in ('wall_seconds','processing_fps','timing','postprocess_wall_seconds') if k in summary}
 prior=summary.pop('postprocess',None)
 summary['upstream_head_filter026']=dict(summary=data['inputs']['filtered_ball_summary'],postprocess=prior,historical_timing=historical)
 summary['ball_tracks_sha256']=digest(csv_path)
 if 'csv_sha256' in summary: summary['csv_sha256']=summary['ball_tracks_sha256']
 summary['state_counts']=dict(Counter(r['state'] for r in rows))
 for state in ('observed','pending','unknown'):
  if state+'_frames' in summary: summary[state+'_frames']=summary['state_counts'].get(state,0)
 summary['candidate_recovery028']=True
 summary['postprocess']=dict(profile_name=PROFILE,status='running',profile=policy.profile(),code=record(__file__),protocol=record(PROTOCOL),
  candidate_freeze=record(freeze_path),input_files=data['inputs'],source=data['source'],
  recovered_frames=[r['source_frame'] for r in changes],recovered_count=len(changes),
  context_policy='explicitly_skipped' if skip_context else 'recomputed_from_recovered_current_points',
  limits='Single frozen experimental028 rule. Actual current primary candidate centers only; no recovery-fed anchor, interpolated output, identity or contact proof. No independent accuracy or full-pipeline speed follows from cache postprocessing.')
 summary['limits']=summary['postprocess']['limits']
 summary_path=output/'summary.json';write(summary_path,summary)
 write(output/'recovery_audit.json',dict(schema='anchored_candidate_recovery_audit028',source=data['source'],inputs=data['inputs'],changes=changes,frames=diagnostics))
 try:
  if not skip_context:
   from vision.filter_ball_heads import _prepare_runtime
   _prepare_runtime()
   if context_builder is None:
    from vision.control_context import run as context_builder
   model=Path(data['people']['model']).resolve()
   context_builder(Path(players_csv).resolve(),csv_path,model,output/'control_context.json')
   from vision.control_context import load_context
   load_context(output/'control_context.json',Path(players_csv).resolve(),csv_path,summary)
   summary['postprocess']['control_context']=record(output/'control_context.json')
  check(data['bindings']);frozen(freeze_path,freeze_sha256)
  summary['postprocess']['status']='verified_derivation'
 except BaseException as error:
  summary['postprocess']['status']='failed_preserved';summary['postprocess']['error']=dict(type=type(error).__name__,message=str(error));raise
 finally:
  summary['postprocess_wall_seconds']=round(time.perf_counter()-started,6)
  summary['postprocess']['completed_at']=datetime.now(timezone.utc).isoformat();write(summary_path,summary)
 return summary

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--players',type=Path,required=True);p.add_argument('--ball',type=Path,required=True)
 p.add_argument('--calls',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--freeze',type=Path,required=True);p.add_argument('--freeze-sha256',required=True)
 p.add_argument('--skip-context',action='store_true',help='Explicitly omit context recomputation for research scoring')
 a=p.parse_args(argv)
 try: summary=run(a.players,a.ball,a.calls,a.output,a.freeze,a.freeze_sha256,skip_context=a.skip_context)
 except (OSError,ValueError,KeyError,TypeError) as e:p.error(str(e))
 print(json.dumps(dict(output=str(a.output.resolve()),recovered_frames=summary['postprocess']['recovered_frames'],status=summary['postprocess']['status'])))
 return summary
if __name__=='__main__': main()
