"""Open reserved041 provider labels only after FINAL028 and a positive known gate.

The pinned026 pure converter is reused without changing reference semantics.
Importing this module performs no network, model inference or GT payload access.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib,importlib,json,os,struct,time,zlib
from pathlib import Path
from urllib.request import Request,urlopen

ROOT=Path(__file__).resolve().parents[2]
PURE_PATH=ROOT/'experiments/ball/prepare_gsr_ball_reference026.py'
EVALUATOR_PATH=ROOT/'experiments/ball/evaluate_acceptance028.py'
PURE_SHA256='0df1dce60e85a912ddcff74cc75595699af98e24e7879ec13b499a40a2501742'
REV='3cc710eb6d53a23350a3d2863311c1c0a2e645d7'
URL=f'https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/{REV}/valid.zip'
ARCHIVE_BYTES=11169497921
MAX_CUMULATIVE_NETWORK=120_000_000
KNOWN_GAME_IDS={'1','2','4','5','6','7','8','9','10','11'}
REQUIRED_CASES={'sngs081','snmot189','sngs021','absence75','absence94','absence224'}

def now():return datetime.now(timezone.utc).isoformat()
def digest(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def record(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=digest(path),bytes=path.stat().st_size)
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write_new(path,value):
 with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def _valid_sha(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _records(value):
 if isinstance(value,dict):
  if 'path' in value and 'sha256' in value:
   if not isinstance(value['path'],str) or not _valid_sha(value['sha256']):raise ValueError('Malformed evidence path/SHA record')
   row=dict(path=str(Path(value['path']).resolve()),sha256=value['sha256'])
   if 'bytes' in value:
    if type(value['bytes']) is not int or value['bytes']<0:raise ValueError('Invalid evidence byte count')
    row['bytes']=value['bytes']
   yield row
  for child in value.values():yield from _records(child)
 elif isinstance(value,list):
  for child in value:yield from _records(child)
def _check_records(records):
 for name,r in records.items():
  if digest(r['path'])!=r['sha256'] or ('bytes' in r and Path(r['path']).stat().st_size!=r['bytes']):raise ValueError(f'Frozen/gate/source evidence changed: {name}')
def _case_name(name):
 name=str(name).lower().replace('-','').replace('_','')
 return 'sngs081' if name in ('sngs081','dev081','development081') else name

def _checked_record(value,label,*,require_bytes=False):
 if not isinstance(value,dict) or not isinstance(value.get('path'),str) or not _valid_sha(value.get('sha256')):
  raise ValueError(f'{label} must be a bound path/SHA evidence record')
 if require_bytes and (type(value.get('bytes')) is not int or value['bytes']<0):
  raise ValueError(f'{label} requires its actual byte count')
 actual=record(value['path'])
 if actual['sha256']!=value['sha256'] or ('bytes' in value and actual['bytes']!=value['bytes']):
  raise ValueError(f'{label} SHA256/size mismatch')
 return actual

def _frozen_evaluator(freeze_record,freeze_sha256):
 bound=_checked_record(freeze_record,'Case candidate freeze')
 if bound['sha256']!=freeze_sha256:raise ValueError('Case report belongs to a different candidate freeze')
 frozen=read_json(bound['path'])
 if frozen.get('schema')!='FINAL028V1':raise ValueError('Case report must bind the actual FINAL028V1 freeze')
 matches=[r for r in _records(frozen) if Path(r['path']).resolve()==EVALUATOR_PATH.resolve()]
 if not matches or len({r['sha256'] for r in matches})!=1:raise ValueError('Candidate freeze must pin the actual028 evaluator')
 return _checked_record(matches[0],'Frozen028 evaluator')

def _frame_list(report,key,start,count):
 rows=report.get(key)
 if not isinstance(rows,list) or any(type(n) is not int or not start<=n<start+count for n in rows) or len(rows)!=len(set(rows)):
  raise ValueError(f'Invalid evaluator frame list: {key}')
 return rows

def _check_report_details(report):
 start,count=report.get('source_start_frame'),report.get('processed_frames')
 if type(start) is not int or start<0 or type(count) is not int or count<1:raise ValueError('Invalid evaluator window')
 if report.get('schema')!='frozen_anchored_recovery_comparison028' or report.get('tolerance_pixels')!=20:
  raise ValueError('Unexpected028 evaluator report/schema/metric')
 details=report.get('details')
 if not isinstance(details,list) or not details or len(details)>count:raise ValueError('Missing or excessive evaluator details')
 categories=('correct','wrong','missing','false_presence','absent_unknown','uncertain')
 before={k:0 for k in categories};after={k:0 for k in categories};numbers=[]
 expected_correct=[];expected_wrong=[];expected_lost=[];reviewed=set()
 for row in details:
  if not isinstance(row,dict):raise ValueError('Invalid evaluator detail')
  n,b,c=row.get('source_frame'),row.get('before'),row.get('after')
  if type(n) is not int or not start<=n<start+count or b not in categories or c not in categories:
   raise ValueError('Evaluator detail is outside the declared window or score categories')
  numbers.append(n);before[b]+=1;after[c]+=1
  if c=='correct' and b!='correct':expected_correct.append(n)
  if c in ('wrong','false_presence') and b!=c:expected_wrong.append(n)
  if b=='correct' and c!='correct':expected_lost.append(n)
  if b!='uncertain':reviewed.add(n)
 if len(numbers)!=len(set(numbers)):raise ValueError('Duplicate evaluator reference details')
 for key,expected in [('before',before),('after',after)]:
  actual=report.get(key)
  if not isinstance(actual,dict) or set(actual)!=set(categories) or any(type(actual[k]) is not int or actual[k]!=expected[k] for k in categories):
   raise ValueError('Evaluator metric totals disagree with its frame details')
 lists={key:_frame_list(report,key,start,count) for key in ('newly_correct_frames','newly_wrong_frames','lost_correct_frames','added_current_points','unreviewed_added_frames')}
 for key,expected in [('newly_correct_frames',expected_correct),('newly_wrong_frames',expected_wrong),('lost_correct_frames',expected_lost)]:
  if lists[key]!=expected:raise ValueError('Evaluator change lists disagree with its frame details')
 if not set(lists['newly_correct_frames']).issubset(lists['added_current_points']):raise ValueError('Correct gains are not supported by added-current-point rows')
 unreviewed=[n for n in lists['added_current_points'] if n not in reviewed]
 if lists['unreviewed_added_frames']!=unreviewed or report.get('all_changes_reviewed') is not (not unreviewed):
  raise ValueError('Evaluator reviewed-change scope is inconsistent')
 return lists

def _check_gate(gate,freeze_sha256,*,frozen_evaluator=None,evidence_out=None):
 if gate.get('status')!='passed_known_gate' or gate.get('candidate_freeze_sha256')!=freeze_sha256:
  raise ValueError('Known gate must pass for this exact FINAL028 candidate')
 for key in ('newly_wrong_total','lost_correct_total','newly_correct_total'):
  if type(gate.get(key)) is not int or gate[key]<0:raise ValueError('Known gate totals must be nonnegative integers')
 cases=gate.get('cases')
 if not isinstance(cases,dict):raise ValueError('Known gate cases must map the exact six names to bound evaluator reports')
 normalized={}
 for name,value in cases.items():
  canonical=_case_name(name)
  if canonical in normalized:raise ValueError('Duplicate known-case alias')
  normalized[canonical]=value
 if set(normalized)!=REQUIRED_CASES:raise ValueError('Known gate must contain exactly the six predeclared cases; extras cannot supply gains')
 totals=dict(newly_correct_total=0,newly_wrong_total=0,lost_correct_total=0);verified={}
 for name,value in normalized.items():
  bound=_checked_record(value,f'Known-case evaluator result {name}',require_bytes=True)
  report=read_json(bound['path'])
  if _case_name(report.get('case_id',''))!=name:raise ValueError('Evaluator case_id does not match the known-gate key')
  expected=_frozen_evaluator(report.get('candidate_freeze'),freeze_sha256)
  if frozen_evaluator is not None:
   current=_checked_record(frozen_evaluator,'Preflight frozen evaluator')
   if current['path']!=expected['path'] or current['sha256']!=expected['sha256']:raise ValueError('Case evaluator differs from the parent candidate freeze')
  evidence=report.get('evidence')
  if not isinstance(evidence,dict):raise ValueError('Evaluator result lacks bound evidence')
  evaluator=_checked_record(evidence.get('evaluator'),'Evaluator implementation',require_bytes=True)
  if evaluator['path']!=str(EVALUATOR_PATH.resolve()) or evaluator['sha256']!=expected['sha256']:
   raise ValueError('Known-case result was not bound to the actual frozen028 evaluator')
  evidence_freeze=_checked_record(evidence.get('candidate_freeze'),'Evaluator input candidate freeze')
  if evidence_freeze['sha256']!=freeze_sha256:raise ValueError('Evaluator evidence binds a different candidate freeze')
  if report.get('all_protected_baseline_rows_unchanged') is not True or report.get('passed_nonregression') is not True:
   raise ValueError('Every required known case must preserve protected rows and pass nonregression')
  lists=_check_report_details(report)
  if lists['newly_wrong_frames'] or lists['lost_correct_frames']:
   raise ValueError('Known-case evaluator reports new wrong or lost correct points')
  totals['newly_correct_total']+=len(lists['newly_correct_frames'])
  totals['newly_wrong_total']+=len(lists['newly_wrong_frames'])
  totals['lost_correct_total']+=len(lists['lost_correct_frames'])
  verified[f'case_report_{name}']=bound
  for i,r in enumerate(_records(evidence)):
   checked=_checked_record(r,f'{name} evaluator evidence {i}')
   verified[f'case_evidence_{name}_{i}']=checked
 for key,total in totals.items():
  if gate[key]!=total:raise ValueError('Declared known-gate totals disagree with the six actual evaluator reports')
 if totals['newly_wrong_total'] or totals['lost_correct_total'] or totals['newly_correct_total']<=0:
  raise ValueError('Reserved GT stays closed unless the exact six known reports add correct points without new wrong/lost correct points')
 _check_records(verified)
 if evidence_out is not None:evidence_out.update(verified)
 return sorted(normalized)

def _preflight(source_plan,freeze_file,freeze_sha256,known_gate,known_gate_sha256):
 source_plan,freeze_file,known_gate=(Path(x).resolve() for x in (source_plan,freeze_file,known_gate))
 if not _valid_sha(freeze_sha256) or digest(freeze_file)!=freeze_sha256:raise ValueError('Candidate freeze SHA256 mismatch')
 frozen=read_json(freeze_file)
 if frozen.get('schema')!='FINAL028V1' or frozen.get('no_inference_authorized') is True:
  raise ValueError('Reserved reference opening requires the parent FINAL028V1 freeze')
 if not _valid_sha(known_gate_sha256) or digest(known_gate)!=known_gate_sha256:raise ValueError('Known-gate SHA256 mismatch')
 gate=read_json(known_gate)
 pins={}
 for r in _records(frozen):
  if r['path'] in pins and pins[r['path']]['sha256']!=r['sha256']:raise ValueError('Conflicting frozen evidence hashes')
  pins[r['path']]=r
 if not pins:raise ValueError('Candidate freeze lacks file/model/source pins')
 evaluator_key=str(EVALUATOR_PATH.resolve())
 if evaluator_key not in pins:raise ValueError('Candidate freeze must pin the actual028 evaluator before GT opening')
 inputs={f'frozen_{i}':r for i,r in enumerate(pins.values())}
 inputs.update(candidate_freeze=record(freeze_file),known_gate=record(known_gate))
 _check_records(inputs)
 case_evidence={}
 case_names=_check_gate(gate,freeze_sha256,frozen_evaluator=pins[evaluator_key],evidence_out=case_evidence)
 for name,r in case_evidence.items():inputs['known_gate_'+name]=r
 for i,r in enumerate(_records(gate)):inputs[f'known_gate_evidence_{i}']=r
 _check_records(inputs)
 declared=frozen.get('source_plan')
 if not isinstance(declared,dict) or Path(declared.get('path','')).resolve()!=source_plan:
  raise ValueError('Only the original frozen reserved source plan may open041 GT')
 if str(source_plan) not in pins or pins[str(source_plan)]['sha256']!=digest(source_plan):raise ValueError('Reserved source plan was not frozen')
 for path in (Path(__file__).resolve(),PURE_PATH):
  if str(path) not in pins or pins[str(path)]['sha256']!=digest(path):raise ValueError(f'Reference implementation must be frozen: {path}')
 if digest(PURE_PATH)!=PURE_SHA256:raise ValueError('Pinned026 pure reference converter changed')
 plan=read_json(source_plan);sources=plan.get('sources')
 if not isinstance(sources,list) or len(sources)!=1:raise ValueError('One fixed reserved source required')
 source=sources[0]
 if (source.get('id')!='sngs041' or source.get('sequence')!='SNGS-041' or source.get('start_frame')!=0 or
   source.get('count')!=300 or source.get('fps')!=25 or source.get('width')!=1920 or source.get('height')!=1080):
  raise ValueError('Only predeclared041first300originalframes are supported')
 for name,path,expected in [('source',source['video'],source['source_sha256']),
   ('source_manifest',source['source_manifest'],source['source_manifest_sha256'])]:
  r=record(path)
  if r['path'] not in pins or r['sha256']!=expected or pins[r['path']]['sha256']!=r['sha256']:
   raise ValueError(f'Original reserved {name} binding changed or was not frozen')
  inputs[name]=r
 for name in ('selection_record','zip_member_metadata','network_accounting'):
  r=plan[name]
  if str(Path(r['path']).resolve()) not in pins or digest(r['path'])!=r['sha256']:
   raise ValueError(f'Reserved {name} must remain frozen')
  inputs[name]=record(r['path'])
 metadata=read_json(inputs['zip_member_metadata']['path'])
 member=metadata.get('future_gt_member')
 if (metadata.get('archive_url')!=URL or metadata.get('archive_bytes')!=ARCHIVE_BYTES or
   not isinstance(member,dict) or member.get('filename')!='SNGS-041/Labels-GameState.json'):
  raise ValueError('Exact pinned official041 GT member metadata required')
 for key in ('header_offset','compress_type','compress_size','file_size','CRC'):
  if type(member.get(key)) is not int or member[key]<0:raise ValueError('Invalid GT member metadata')
 if (member['compress_type'] not in (0,8) or not 0<member['compress_size']<=5_000_000 or
   not 0<member['file_size']<=30_000_000 or member['header_offset']+member['compress_size']+1024>ARCHIVE_BYTES):
  raise ValueError('Bounded GT member budget/geometry exceeded')
 budget=read_json(inputs['network_accounting']['path']);prior=budget.get('reserved_upper_bound_bytes')
 if type(prior) is not int or prior<0 or budget.get('limit_bytes')!=MAX_CUMULATIVE_NETWORK or prior+member['compress_size']+1024>MAX_CUMULATIVE_NETWORK:
  raise ValueError('Cumulative raw plus GT network reservation exceeds120MB')
 _check_records(inputs)
 return dict(source_plan=source_plan,source=source,member=member,prior_network_reservation=prior,
  inputs=inputs,gate_cases=case_names,freeze_sha256=freeze_sha256,
  output=source_plan.parent.parent/'provider_reference')

def _write_ledger(path,value):
 """Persist the next reservation before issuing its HTTP request."""
 path=Path(path);temporary=path.with_name(path.name+'.tmp')
 temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
 os.replace(temporary,path)

def _fetch_member(state,dest):
 member=state['member'];start=member['header_offset'];length=member['compress_size']+1024;end=start+length-1
 ledger=dict(schema='reserved028_gt_network_reservations',created_at=now(),limit_bytes=MAX_CUMULATIVE_NETWORK,
  prior_raw_reservation_bytes=state['prior_network_reservation'],reserved_upper_bound_bytes=state['prior_network_reservation'],
  successful_gt_response_bytes=0,attempts=[])
 path=dest/'gt_network_accounting.json'
 for attempt in range(1,4):
  if ledger['reserved_upper_bound_bytes']+length>MAX_CUMULATIVE_NETWORK:raise ValueError('Cumulative120MB network cap reached before GT retry')
  ledger['reserved_upper_bound_bytes']+=length
  row=dict(attempt=attempt,reserved_at=now(),range_start=start,range_end=end,maximum_bytes=length,status='reserved_before_request')
  ledger['attempts'].append(row);_write_ledger(path,ledger)
  try:
   request=Request(URL,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
   with urlopen(request,timeout=25) as response:
    if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{ARCHIVE_BYTES}':
     raise ValueError('Unexpected official GT range response')
    raw=response.read(length+1)
   if len(raw)!=length:raise ValueError('Incomplete official GT response')
   ledger['successful_gt_response_bytes']+=len(raw);row.update(status='complete',completed_at=now(),response_bytes=len(raw))
   _write_ledger(path,ledger)
   break
  except (TimeoutError,OSError) as error:
   row.update(status='failed_reserved',completed_at=now(),error_type=type(error).__name__,error=str(error));_write_ledger(path,ledger)
   if attempt==3:raise
   time.sleep(attempt)
  except ValueError as error:
   row.update(status='rejected_response',completed_at=now(),error_type=type(error).__name__,error=str(error));_write_ledger(path,ledger)
   raise
 else:raise ValueError('GT range attempts exhausted')
 fields=struct.unpack('<4s5H3I2H',raw[:30])
 if fields[0]!=b'PK\x03\x04' or fields[2]&1 or fields[3]!=member['compress_type']:raise ValueError('Official GT ZIP local header mismatch')
 header_size=30+fields[-2]+fields[-1]
 if header_size>1024 or raw[30:30+fields[-2]].decode('utf-8')!=member['filename']:
  raise ValueError('Official GT ZIP local filename/header mismatch')
 compressed=raw[header_size:header_size+member['compress_size']]
 if len(compressed)!=member['compress_size']:raise ValueError('Truncated compressed GT member')
 (dest/'Labels-GameState.zip_local_header.bin').write_bytes(raw[:header_size])
 (dest/'Labels-GameState.deflate').write_bytes(compressed)
 if member['compress_type']==8:
  decoder=zlib.decompressobj(-15);payload=decoder.decompress(compressed,member['file_size']+1)
  if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:raise ValueError('Invalid or oversized deflate GT member')
 else:payload=compressed
 if len(payload)!=member['file_size'] or zlib.crc32(payload)!=member['CRC']:
  raise ValueError('Official GT expanded size/CRC mismatch')
 (dest/'Labels-GameState.json').write_bytes(payload)
 return payload,ledger

def run(source_plan,freeze_file,freeze_sha256,known_gate,known_gate_sha256):
 state=_preflight(source_plan,freeze_file,freeze_sha256,known_gate,known_gate_sha256)
 dest=state['output']
 if dest.exists():raise FileExistsError('Preserve existing or partial028 provider reference folder')
 dest.mkdir(parents=True,exist_ok=False)
 receipt=dict(schema='authorized_reserved_reference_open028',started_at=now(),status='authorized_before_download',
  source_id='sngs041',candidate_freeze_sha256=freeze_sha256,known_gate_sha256=known_gate_sha256,
  known_gate_cases=state['gate_cases'],inputs=state['inputs'],ground_truth_payload_downloaded=False,
  source_frame_range=[0,299],official_dataset='SoccerNet/SN-GSR-2024',official_revision=REV,
  official_member=state['member']['filename'],pure_converter=dict(path=str(PURE_PATH),sha256=PURE_SHA256),
  foundation_pretraining_overlap='Unknown; no unseen-pretraining claim',reference_coordinates_from_models=False)
 write_new(dest/'opening_authorization.json',receipt)
 try:
  _check_records(state['inputs'])
  raw,ledger=_fetch_member(state,dest)
  _check_records(state['inputs'])
  receipt['ground_truth_payload_downloaded']=True;receipt['provider_gt_sha256']=digest(dest/'Labels-GameState.json')
  payload=json.loads(raw);info=payload.get('info')
  game=str(info.get('game_id')) if isinstance(info,dict) else ''
  certification=dict(schema='reserved028_official_game_certification',certified_at=now(),source_id='sngs041',provider_game_id=game,
   expected_game_id='3',known_recorded_local_game_ids=sorted(KNOWN_GAME_IDS,key=int),passed=game=='3' and game not in KNOWN_GAME_IDS,
   provider_info=info,provider_gt_sha256=receipt['provider_gt_sha256'],source_sha256=state['source']['source_sha256'],
   foundation_pretraining_overlap_unknown=True,prior_raw040_scout_exposure_disclosed=True,
   candidate_freeze_sha256=freeze_sha256,known_gate_sha256=known_gate_sha256)
  write_new(dest/'game_certification.json',certification)
  if not certification['passed']:raise ValueError('Reserved source is not independently certified as expected new local game3; no references converted')
  # The exact original pure converter decides missing/invalid/occluded status.
  if digest(PURE_PATH)!=PURE_SHA256:raise ValueError('Pinned pure converter changed before conversion')
  module=importlib.import_module('experiments.ball.prepare_gsr_ball_reference026')
  if Path(module.__file__).resolve()!=PURE_PATH:raise ValueError('Unexpected pure converter import location')
  reference,audit=module.convert(payload,state['source'])
  if [r['source_frame'] for r in reference['frames']]!=list(range(300)):raise ValueError('Unexpected converted reference window')
  _check_records(state['inputs'])
  write_new(dest/'ball_reference.json',reference)
  audit.update(wrapper_schema='authorized_gsr_ball_reference028',created_at=now(),official_dataset='SoccerNet/SN-GSR-2024',
   official_revision=REV,official_gt_member=state['member']['filename'],provider_gt_sha256=receipt['provider_gt_sha256'],
   provider_gt_zip_crc32=f"{state['member']['CRC']:08x}",provider_gt_compressed_bytes=state['member']['compress_size'],
   candidate_freeze_sha256=freeze_sha256,known_gate_sha256=known_gate_sha256,game_certification=record(dest/'game_certification.json'),
   pure_converter_sha256=PURE_SHA256,ball_reference_sha256=digest(dest/'ball_reference.json'))
  write_new(dest/'conversion_audit.json',audit)
  files=[dest/name for name in ('opening_authorization.json','Labels-GameState.zip_local_header.bin','Labels-GameState.deflate',
   'Labels-GameState.json','game_certification.json','ball_reference.json','conversion_audit.json','gt_network_accounting.json')]
  final=dict(schema='official_ball_reference_freeze028',created_at=now(),source_id='sngs041',source_sha256=state['source']['source_sha256'],
   source_frame_range=[0,299],count=300,width=1920,height=1080,fps=25,provider_game_id=game,
   official_revision=REV,candidate_freeze_sha256=freeze_sha256,known_gate_sha256=known_gate_sha256,
   reference_sha256=digest(dest/'ball_reference.json'),visibility_counts=audit['visibility_counts'],reason_counts=audit['reason_counts'],
   pure_converter_sha256=PURE_SHA256,network_reserved_upper_bound_bytes=ledger['reserved_upper_bound_bytes'],
   no_absence_inferred=True,foundation_pretraining_overlap_unknown=True,files=[record(p) for p in files])
  write_new(dest/'reference_freeze.json',final)
  receipt.update(status='verified_reference028',completed_at=now(),visibility_counts=audit['visibility_counts'],
   reference_freeze=record(dest/'reference_freeze.json'),reference=record(dest/'ball_reference.json'))
 except BaseException as error:
  receipt.update(status='failed_preserved',completed_at=now(),error=dict(type=type(error).__name__,message=str(error)));raise
 finally:
  network_path=dest/'gt_network_accounting.json'
  if network_path.exists():
   network=read_json(network_path)
   receipt['gt_download_attempted']=bool(network['attempts'])
   receipt['successful_gt_response_bytes']=network['successful_gt_response_bytes']
   receipt['ground_truth_payload_downloaded']=network['successful_gt_response_bytes']>0
   receipt['network_reserved_upper_bound_bytes']=network['reserved_upper_bound_bytes']
  receipt['expanded_payload_integrity_verified']=(dest/'Labels-GameState.json').is_file()
  receipt['reference_created']=(dest/'ball_reference.json').is_file()
  write_new(dest/'completion_receipt.json',receipt)
 return receipt

def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--source-plan',type=Path,required=True);parser.add_argument('--freeze-file',type=Path,required=True)
 parser.add_argument('--freeze-sha256',required=True);parser.add_argument('--known-gate',type=Path,required=True)
 parser.add_argument('--known-gate-sha256',required=True);args=parser.parse_args(argv)
 try:result=run(args.source_plan,args.freeze_file,args.freeze_sha256,args.known_gate,args.known_gate_sha256)
 except (OSError,ValueError,KeyError,TypeError) as error:parser.error(str(error))
 print(json.dumps(dict(status=result['status'],source_id=result['source_id'],reference=result['reference'],visibility_counts=result['visibility_counts'])))
 return result
if __name__=='__main__':main()
