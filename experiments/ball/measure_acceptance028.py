"""Measure a frozen028 raw baseline and detector flow; never parse ball references.

This driver performs the fixed enhanced019 pipeline once. Person tracking is
newly measured and reused by the ball stage. It does not apply head filtering,
recover candidates, or claim an instrumentation-off CSV comparison.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime,timezone
import hashlib,json,math,os,sys,time
from pathlib import Path
from experiments.ball.capture_candidate_flow027 import DetectCapture,build_frame_index

ROOT=Path(__file__).resolve().parents[2]
POLICY_FILES=(
 'experiments/ball/measure_acceptance028.py','experiments/ball/capture_candidate_flow027.py',
 'vision/team_tracking.py','vision/track_ball.py','vision/ball_profiles.py',
 'vision/ball_tracking.py','vision/ball_fusion.py','vision/ball_additional_recovery.py',
 'vision/ball_quality.py','vision/airborne_recovery.py','vision/ball_patch_recovery.py',
 'vision/validation.py','vision/track_players.py','vision/team_colors.py',
 'vision/person_pitch.py','vision/player_velocity_stitch.py','vision/inference_runtime.py',
 'project_paths.py')
FIXED=dict(search='association_verified',imgsz=960,fusion_policy='demand',quality_mode='edge',
 recover_closeups=True,quality_recovery=True,ball_class=0,
 person_identity_stitch=True,person_pitch_filter=True)

def digest(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def file_record(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=digest(path),bytes=path.stat().st_size)
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def policy_paths():return [ROOT/name for name in POLICY_FILES]

def _valid_sha(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _freeze_records(value):
 """Extract actual path/SHA records from the parent's generic nested freeze."""
 if isinstance(value,dict):
  if 'path' in value and 'sha256' in value:
   if not isinstance(value['path'],str) or not _valid_sha(value['sha256']):raise ValueError('Malformed frozen path/SHA record')
   yield dict(path=str(Path(value['path']).resolve()),sha256=value['sha256'])
  for child in value.values():yield from _freeze_records(child)
 elif isinstance(value,list):
  for child in value:yield from _freeze_records(child)

def _check_records(records):
 for name,record in records.items():
  if digest(record['path'])!=record['sha256']:raise ValueError(f'Measurement input/code/model changed: {name}')

def _source_from_plan(plan):
 if 'sources' in plan:
  if not isinstance(plan['sources'],list) or len(plan['sources'])!=1:raise ValueError('Measurement requires exactly one fixed source')
  row=plan['sources'][0]
  source=dict(id=row['id'],path=row['video'],sha256=row['source_sha256'],
    start=row.get('start_frame'),count=row.get('count'),fps=row.get('fps'))
  for key in ('width','height','source_manifest','source_manifest_sha256','provider_game_id','inferred_game_id'):
   if key in row:source[key]=row[key]
 elif isinstance(plan.get('source'),dict):
  row=plan['source']
  source=dict(id=plan['source_id'],path=row['path'],sha256=row['sha256'],
    start=plan.get('source_start_frame',0),count=plan.get('processed_frames'),
    fps=plan.get('source_fps',plan.get('fps')))
  for key in ('width','height','source_manifest','source_manifest_sha256','provider_game_id','inferred_game_id'):
   if key in plan:source[key]=plan[key]
 else:raise ValueError('Unsupported source-plan metadata shape')
 if (not isinstance(source['id'],str) or not source['id'] or type(source['start']) is not int or source['start']<0 or
   type(source['count']) is not int or source['count']<1 or isinstance(source['fps'],bool) or
   not isinstance(source['fps'],(int,float)) or not math.isfinite(source['fps']) or source['fps']<=0):
  raise ValueError('Measurement requires a valid fixed source window/FPS')
 if source['id']=='sngs041' and (source['start']!=0 or source['count']!=300 or source['fps']!=25):
  raise ValueError('Reserved041 must retain its predeclared first300frames at25FPS')
 if not _valid_sha(source['sha256']):raise ValueError('Source plan lacks valid source SHA256')
 source['path']=str(Path(source['path']).resolve())
 return source

def _preflight(source_plan,output,freeze,freeze_sha256):
 output,source_plan,freeze=(Path(x).resolve() for x in (output,source_plan,freeze))
 if output.exists():raise FileExistsError(f'Measurement output already exists: {output}')
 if not _valid_sha(freeze_sha256) or digest(freeze)!=freeze_sha256:raise ValueError('Supplied candidate freeze SHA256 mismatch')
 frozen=read_json(freeze);pins={}
 for record in _freeze_records(frozen):
  path=record['path']
  if path in pins and pins[path]['sha256']!=record['sha256']:raise ValueError('Conflicting frozen file hashes')
  pins[path]=record
 if not pins:raise ValueError('Candidate freeze has no file/model/source records')
 inputs={f'frozen_{i}':record for i,record in enumerate(pins.values())}
 inputs['candidate_freeze']=file_record(freeze)
 _check_records(inputs)
 for path in policy_paths():
  key=str(path.resolve())
  if key not in pins:raise ValueError(f'Candidate freeze must pin measurement policy: {path}')
  if pins[key]['sha256']!=digest(path):raise ValueError(f'Frozen measurement code mismatch: {path}')
 plan=read_json(source_plan);source=_source_from_plan(plan)
 inputs['source_plan']=file_record(source_plan);inputs['source']=file_record(source['path'])
 if inputs['source']['sha256']!=source['sha256']:raise ValueError('Source video SHA256 mismatch')
 plan_pinned=str(source_plan) in pins
 # The reserved source must be frozen. Separate, already-known regression
 # requests can be bound as new measurement requests without retuning policy.
 declared_plan=frozen.get('source_plan')
 if not isinstance(declared_plan,dict) or 'path' not in declared_plan or 'sha256' not in declared_plan:
  raise ValueError('Candidate freeze must declare its canonical reserved source plan')
 declared_plan_path=Path(declared_plan['path']).resolve()
 reserved=_source_from_plan(read_json(declared_plan_path))
 same_reserved_media=(Path(source['path'])==Path(reserved['path']) or source['sha256']==reserved['sha256'])
 if same_reserved_media and (source_plan!=declared_plan_path or
   any(source[key]!=reserved[key] for key in ('id','path','sha256','start','count','fps'))):
  raise ValueError('Reserved media must use the original frozen source plan, identity and window')
 if (source['id']=='sngs041' or source_plan==declared_plan_path or same_reserved_media) and not plan_pinned:
  raise ValueError('Reserved source plan is missing from candidate freeze')
 if not plan_pinned and plan.get('source_role',plan.get('role')) not in ('known_regression','development'):
  raise ValueError('An unfrozen source request must be explicitly known_regression or development')
 if plan_pinned and str(Path(source['path']).resolve()) not in pins:raise ValueError('Frozen source plan must also pin the video asset')
 if source.get('source_manifest'):
  manifest_path=Path(source['source_manifest']).resolve();manifest=read_json(manifest_path)
  inputs['source_manifest']=file_record(manifest_path)
  if inputs['source_manifest']['sha256']!=source.get('source_manifest_sha256'):raise ValueError('Original-source manifest SHA256 mismatch')
  if (manifest.get('source_sha256')!=source['sha256'] or
    not math.isclose(float(manifest.get('fps',0)),source['fps'],rel_tol=0,abs_tol=.001) or
    type(manifest.get('count')) is not int or manifest['count']<source['start']+source['count']):
   raise ValueError('Original-source manifest window/video binding mismatch')
  if plan_pinned and str(manifest_path) not in pins:raise ValueError('Frozen source manifest must be pinned by candidate freeze')
 from vision.ball_profiles import load_enhanced
 from project_paths import DEFAULT_MODEL
 profile=load_enhanced();person=DEFAULT_MODEL.with_name('yolov8m.pt').resolve();models={}
 for role,path in [('person',person),*[(r,profile[r]) for r in ('primary','fusion','auxiliary','classifier')],('profile',profile['profile_file']),('patch_config',profile['patch_config'])]:
  record=file_record(path)
  if record['path'] not in pins or pins[record['path']]['sha256']!=record['sha256']:
   raise ValueError(f'Candidate freeze does not pin current {role} asset')
  inputs['asset_'+role]=record
  if role in ('primary','fusion','auxiliary'):models[record['path']]=dict(record,role=role)
 _check_records(inputs)
 return dict(output=output,source=source,source_plan=plan,inputs=inputs,models=models,profile=profile,
   person_model=person,request_source_plan_in_candidate_freeze=plan_pinned,
   freeze_authorizes_measurement=frozen.get('schema')=='FINAL028V1' and frozen.get('no_inference_authorized') is not True)

def _prepare_runtime():
 runtime=ROOT/'outputs/ball_training/cuda_packages'
 if (runtime/'torch/__init__.py').is_file() and 'torch' not in sys.modules:sys.path.insert(0,str(runtime))
 os.environ.setdefault('YOLO_AUTOINSTALL','false')
 return runtime

def _check_summary(summary,source,model_path,model_sha):
 if (Path(summary['source']).resolve()!=Path(source['path']) or summary.get('source_sha256')!=source['sha256'] or
  summary.get('source_start_frame')!=source['start'] or summary.get('processed_frames')!=source['count'] or
  not math.isclose(float(summary.get('source_fps',0)),source['fps'],rel_tol=0,abs_tol=.001) or
  Path(summary['model']).resolve()!=Path(model_path).resolve() or summary.get('model_sha256')!=model_sha):
  raise ValueError('Measured source/window/model summary mismatch')

def run(source_plan,output,freeze,freeze_sha256):
 """Create one new raw baseline under a supplied frozen candidate manifest."""
 state=_preflight(source_plan,output,freeze,freeze_sha256)
 if not state['freeze_authorizes_measurement']:
  raise ValueError('Neural measurements require the parent FINAL028V1 freeze; preflight harnesses do not authorize inference')
 inputs,source,profile,out=state['inputs'],state['source'],state['profile'],state['output']
 index=build_frame_index(source['path'],source['start'],source['count'],expected_source_sha256=source['sha256'],expected_fps=source['fps'])
 for key,axis in [('height',0),('width',1)]:
  if key in source and source[key]!=index.metadata['frame_shape_hwc'][axis]:raise ValueError('Source-plan/video geometry mismatch')
 _check_records(inputs);runtime=_prepare_runtime()
 import torch,ultralytics
 from vision import team_tracking,track_ball
 if team_tracking.QUALITY_MODEL.resolve()!=state['person_model']:raise ValueError('Person pipeline default model differs from frozen asset')
 _check_records(inputs)
 out.mkdir(parents=True,exist_ok=False)
 capture=DetectCapture(track_ball,index,state['models']);original_detect=track_ball.detect
 started=time.perf_counter()
 receipt=dict(schema='fixed_baseline_measurements028',started_at=datetime.now(timezone.utc).isoformat(),
  status='running',source_id=source['id'],source_role=state['source_plan'].get('source_role',state['source_plan'].get('role','reserved_raw_source')),
  source=dict(path=source['path'],sha256=source['sha256']),inputs=inputs,models=state['models'],
  fixed_parameters=dict(deepcopy(FIXED),source_start_frame=source['start'],processed_frames=source['count'],source_fps=source['fps']),source_frame_index=index.metadata,
  request_source_plan_in_candidate_freeze=state['request_source_plan_in_candidate_freeze'],
  ground_truth_coordinates_loaded=False,neural_selection_or_filter_policy_changed=False,
  baseline_comparison_performed=False,baseline_comparison=None,
  first_measured_baseline_claim='New raw baseline measured once under frozen code; instrumentation-off same-source equality was not separately measured.',
  runtime=dict(python=sys.version,torch=torch.__version__,torch_path=torch.__file__,
    ultralytics=ultralytics.__version__,ultralytics_path=ultralytics.__file__,cuda_available=torch.cuda.is_available(),
    cuda_build=torch.version.cuda,cuda_override_path=str(runtime)),
  limits=['No ball reference coordinates are parsed by this measurement driver.',
   'No head filter or028recovery policy is applied here; outputs are raw enhanced019 baseline measurements.',
   'Source pixel predecoding supports diagnostic provenance and does not supply future pixels to the unchanged selection pipeline.',
   'Measurement/hash/video-render overhead is included; not a live-throughput benchmark.',
   'A new raw baseline is not evidence that tracking accuracy or possession improved.'])
 write_json(out/'receipt.json',receipt)
 try:
  team_tracking.run(video=Path(source['path']),output=out/'players',model=state['person_model'],
    max_frames=source['count'],start_frame=source['start'],identity_stitch=True,pitch_filter=True)
  person_summary=read_json(out/'players/summary.json')
  _check_summary(person_summary,source,state['person_model'],inputs['asset_person']['sha256'])
  if person_summary.get('stride')!=1 or not person_summary.get('identity_stitch') or not person_summary.get('pitch_filter'):
   raise ValueError('Measured person-cache recipe mismatch')
  inputs['players']=file_record(out/'players/tracks.csv');inputs['player_summary']=file_record(out/'players/summary.json')
  receipt['person_cache_is_new_measurement']=True
  receipt['person_inference_device_observer']=person_summary.get('inference_device')
  write_json(out/'receipt.json',receipt);_check_records(inputs)
  with capture:
   track_ball.run(video=Path(source['path']),output=out/'ball',model=profile['primary'],max_frames=source['count'],
    players_csv=out/'players/tracks.csv',search='association_verified',start_frame=source['start'],ball_class=0,imgsz=960,
    recover_closeups=True,fusion_model=profile['fusion'],fusion_policy='demand',quality_recovery=True,
    quality_mode='edge',patch_config=profile['patch_config'],auxiliary_model=profile['auxiliary'])
  _check_records(inputs)
  primary=[c for c in capture.calls if c['model']['role']=='primary']
  if (Counter((c['source_frame'],c['imgsz']) for c in primary)!=Counter((n,s) for n in range(source['start'],source['start']+source['count']) for s in (960,1280)) or
    any(not c['succeeded'] for c in capture.calls)):
   raise ValueError('Missing/failed actual primary scales in detector-call capture')
  ball_summary=read_json(out/'ball/summary.json')
  _check_summary(ball_summary,source,profile['primary'],inputs['asset_primary']['sha256'])
  if Path(ball_summary['cached_players_csv']).resolve()!=(out/'players/tracks.csv').resolve():raise ValueError('Ball measurements do not bind the new person cache')
  from vision.evaluate_control_review import _models
  receipt['measured_model_inventory']=_models(person_summary,ball_summary)
  _check_records({f'measured_model_{i}':r for i,r in enumerate(receipt['measured_model_inventory'])})
  import csv
  with (out/'ball/ball_tracks.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
  if len(rows)!=source['count'] or [int(r['source_frame']) for r in rows]!=list(range(source['start'],source['start']+source['count'])):raise ValueError('Ball CSV does not cover the exact requested source window')
  receipt['status']='verified_measurements028'
 except BaseException as error:
  receipt['status']='failed_preserved';receipt['error']=dict(type=type(error).__name__,message=str(error));raise
 finally:
  write_json(out/'source_frame_index.json',dict(metadata=index.metadata,frames=index.records))
  write_json(out/'detector_calls.json',dict(schema='actual_detector_call_flow027',calls=capture.calls,
   model_inventory=state['models'],verification_errors=capture.verification_errors))
  receipt['completed_at']=datetime.now(timezone.utc).isoformat();receipt['measurement_wall_seconds']=round(time.perf_counter()-started,6)
  receipt['captured_calls']=len(capture.calls);receipt['call_counts_by_role']=dict(Counter(c['model']['role'] for c in capture.calls))
  receipt['deferred_call_count']=sum(c['deferred_history'] for c in capture.calls)
  receipt['detect_callable_restored']=track_ball.detect is original_detect
  files={'source_frame_index.json':out/'source_frame_index.json','detector_calls.json':out/'detector_calls.json',
   'players_tracks.csv':out/'players/tracks.csv','players_summary.json':out/'players/summary.json',
   'ball_tracks.csv':out/'ball/ball_tracks.csv','ball_summary.json':out/'ball/summary.json'}
  receipt['artifacts']={name:file_record(path) for name,path in files.items() if path.is_file()}
  write_json(out/'receipt.json',receipt)
 return receipt

def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--source-plan',type=Path,required=True)
 parser.add_argument('--output',type=Path,required=True)
 parser.add_argument('--freeze',type=Path,required=True)
 parser.add_argument('--freeze-sha256',required=True)
 args=parser.parse_args(argv)
 try:result=run(args.source_plan,args.output,args.freeze,args.freeze_sha256)
 except (OSError,ValueError,KeyError,TypeError) as error:parser.error(str(error))
 print(json.dumps(dict(status=result['status'],source_id=result['source_id'],output=str(args.output.resolve()),
   captured_calls=result['captured_calls'],counts_by_role=result['call_counts_by_role'])))
 return result
if __name__=='__main__':main()
