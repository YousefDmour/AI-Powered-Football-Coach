"""Run fixed source windows in fresh processes and record full offline latency."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
PHASE=ROOT/'outputs/vision/match_validation_024'
CODE=('vision/process_replay.py','vision/replay_timing.py','vision/team_tracking.py','vision/track_ball.py',
      'vision/possession.py','vision/continuity_control.py','vision/temporal_control.py','vision/control_profiles.py',
      'vision/control_context.py','vision/video_dashboard.py','vision/control_overlay.py','vision/ball_profiles.py',
      'config/ball_enhanced_019.json','config/ball_patch_019.json')

def digest(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)

def run(plan_file,selected=None):
 plan_file=Path(plan_file).resolve();plan=read(plan_file);sources={s['id']:s for s in plan['sources']}
 selected=list(sources) if selected is None else selected
 if len(set(selected))!=len(selected) or any(s not in sources for s in selected):raise ValueError('Invalid source selection')
 from vision.ball_profiles import load_enhanced
 from vision.control_profiles import control_profile_metadata
 profile=load_enhanced();policy=control_profile_metadata(25,'temporal')
 snapshot={str(ROOT/p):digest(ROOT/p) for p in CODE};plan_sha=digest(plan_file)
 receipt=PHASE/'run_protocol.json'
 if receipt.exists():
  original=read(receipt)
  if original['code_sha256']!=snapshot or original['plan_sha256']!=plan_sha:raise ValueError('Frozen source/model processing protocol changed')
 else:
  write(receipt,{'schema':'frozen_processing_protocol024','created_at':datetime.now(timezone.utc).isoformat(),'plan_sha256':plan_sha,'code_sha256':snapshot,'ball_profile':'enhanced','control_profile':policy,'no_model_or_threshold_tuning':True,'process_per_source':True,'downloads_and_review_excluded_from_processing_time':True,'dataset_identity':'Two new-to-recorded-experiments source groups; numeric match IDs inferred not provider-certified'})
 for sid in selected:
  s=sources[sid];output=PHASE/'runs'/sid
  if output.exists():raise FileExistsError(output)
  if digest(s['video'])!=s['source_sha256'] or digest(plan_file)!=plan_sha:raise ValueError('Frozen source changed')
  if {p:digest(p) for p in snapshot}!=snapshot:raise ValueError('Processing code changed between runs')
  log=PHASE/'runs'/f'{sid}.log';log.parent.mkdir(parents=True,exist_ok=True)
  command=[sys.executable,'-B','-m','vision.process_replay',s['video'],str(output),'--frames',str(s['count']),
           '--ball-profile','enhanced','--control-profile','temporal','--record-timing']
  print('PROCESSING',sid,s['count'],'frames; fixed profiles; fresh process',flush=True)
  started=time.perf_counter()
  with log.open('x',encoding='utf-8') as stream:subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
  wall=time.perf_counter()-started
  internal=read(output/'timing_internal.json');people=read(output/'players/summary.json');ball=read(output/'ball/summary.json')
  if internal['source_sha256']!=s['source_sha256'] or internal['processed_frames']!=s['count']:raise ValueError('Completed source differs')
  if wall<internal['pipeline_wall_seconds']:raise ValueError('Parent clock precedes pipeline completion')
  stages=internal['stages'];stages['startup_and_other']=wall-sum(stages.values())
  report={'schema':'video_processing_timing024','source':s['video'],'source_sha256':s['source_sha256'],
    'source_fps':internal['source_fps'],'fps':internal['fps'],'source_start_frame':s['start_frame'],
    'processed_frames':s['count'],'clip_duration_seconds':internal['clip_duration_seconds'],
    'timeline_sha256':internal['timeline_sha256'],'profiles':internal['profiles'],
    'timing':{'end_to_end_wall_seconds':wall,'processing_fps':s['count']/wall,
       'real_time_factor':wall/internal['clip_duration_seconds'],'stages':stages},
    'inference_devices':{'players':people.get('inference_device'),'primary_ball':ball.get('inference_device')},
    'measurement_mode':'fresh process wall includes Python startup, model imports/loads, inference, source IO, context, rendering, packaging and finalization; excludes dataset acquisition and manual reference review',
    'os_disk_cache_state':'uncontrolled; protocol preflight hashes may warm file cache',
    'completed_at':datetime.now(timezone.utc).isoformat(),'subprocess_command':command,
    'input_plan_sha256':plan_sha,'frozen_protocol_sha256':digest(receipt),
    'stage_report_sha256':digest(output/'timing_internal.json')}
  write(output/'timing.json',report)
  from vision.quality_report import build_quality_report
  kwargs={'players_csv':output/'players/tracks.csv','ball_csv':output/'ball/ball_tracks.csv'}
  build_quality_report(output/'bundle',output/'timing.json',output=output/'bundle/quality.pending.json',**kwargs)
  build_quality_report(output/'bundle',output/'timing.json',**kwargs)
  print('READY',sid,'wall_seconds',round(wall,2),'processing_fps',round(s['count']/wall,2),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,default=PHASE/'sources/plan.json');p.add_argument('--sources',nargs='+');a=p.parse_args();run(a.plan,a.sources)
if __name__=='__main__':main()
