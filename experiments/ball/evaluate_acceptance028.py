"""Score one frozen028 comparison; reference availability is not prediction."""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

def record(p):
 p=Path(p).resolve()
 with p.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
 return {'path':str(p),'sha256':h,'bytes':p.stat().st_size}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:
  r=csv.DictReader(f); fields=r.fieldnames; data=list(r)
 if not fields or len(fields)!=len(set(fields)) or any(None in x for x in data):raise ValueError('Invalid CSV')
 return fields,data
def finite(v):return not isinstance(v,bool) and isinstance(v,(int,float)) and math.isfinite(v)
def classify(row,label):
 visibility=label['visibility']
 if visibility=='uncertain':return 'uncertain',None
 observed=row['state']=='observed'
 if visibility=='not_visible':return ('false_presence' if observed else 'absent_unknown'),None
 if not observed:return 'missing',None
 x,y=float(row['x']),float(row['y'])
 if not math.isfinite(x) or not math.isfinite(y):raise ValueError('Nonfinite observed point')
 distance=math.hypot(x-label['center'][0],y-label['center'][1])
 return ('correct' if distance<=20 else 'wrong'),distance

def evaluate(case_id,baseline,candidate,reference,reference_sha256,output,reference_source_id=None,reference_kind='known_exposed'):
 output=Path(output).resolve()
 if output.exists():raise FileExistsError(output)
 ref_record=record(reference)
 if ref_record['sha256']!=reference_sha256:raise ValueError('Reference SHA mismatch')
 initial={k:record(v) for k,v in {'baseline_csv':baseline,'candidate_csv':candidate,'baseline_summary':Path(baseline).with_name('summary.json'),'candidate_summary':Path(candidate).with_name('summary.json'),'reference':reference,'evaluator':__file__}.items()}
 initial['reference']=ref_record
 bmeta=read(Path(baseline).with_name('summary.json')); cmeta=read(Path(candidate).with_name('summary.json'))
 if cmeta.get('postprocess',{}).get('status')!='verified_derivation':raise ValueError('Unverified candidate output')
 if initial['baseline_csv']['sha256']!=bmeta['ball_tracks_sha256'] or initial['candidate_csv']['sha256']!=cmeta['ball_tracks_sha256']:raise ValueError('CSV summary hash mismatch')
 bound_baseline=cmeta['postprocess']['input_files']['filtered_ball_csv']
 if bound_baseline['sha256']!=initial['baseline_csv']['sha256'] or Path(bound_baseline['path']).resolve()!=Path(baseline).resolve():raise ValueError('Candidate was derived from a different baseline')
 freeze_record=cmeta['postprocess']['candidate_freeze']
 if record(freeze_record['path'])['sha256']!=freeze_record['sha256'] or read(freeze_record['path']).get('schema')!='FINAL028V1':raise ValueError('Candidate freeze binding is invalid')
 initial['candidate_freeze']=dict(freeze_record)
 source=record(bmeta['source']); initial['source']=source
 for meta in (bmeta,cmeta):
  if meta['source_sha256']!=source['sha256'] or Path(meta['source']).resolve()!=Path(source['path']):raise ValueError('Source mismatch')
 if (bmeta['source_start_frame'],bmeta['processed_frames'],bmeta['source_fps'])!=(cmeta['source_start_frame'],cmeta['processed_frames'],cmeta['source_fps']):raise ValueError('Window mismatch')
 start,count=bmeta['source_start_frame'],bmeta['processed_frames']; bf,br=rows(baseline); cf,cr=rows(candidate)
 expected=list(range(start,start+count))
 if len(br)!=count or len(cr)!=count or [int(r['source_frame']) for r in br]!=expected or [int(r['source_frame']) for r in cr]!=expected:raise ValueError('Nonconsecutive CSV timeline')
 if cf!=bf+['candidate_recovery028_applied','candidate_recovery028_reason']:raise ValueError('Candidate columns do not preserve baseline')
 added=[]
 for b,c in zip(br,cr):
  if c['candidate_recovery028_applied'] not in ('0','1'):raise ValueError('Bad recovery flag')
  protected=b['state']=='observed' or b['head_filter_applied']=='1'
  if protected and (c['candidate_recovery028_applied']!='0' or any(b[k]!=c[k] for k in bf)):raise ValueError('Protected baseline changed')
  if c['candidate_recovery028_applied']=='0' and any(b[k]!=c[k] for k in bf):raise ValueError('Unflagged baseline changed')
  if c['candidate_recovery028_applied']=='1':
   if c['state']!='observed' or c.get('origin')!='anchored_current_pair028':raise ValueError('Bad recovery output')
   added.append(int(c['source_frame']))
 document=read(reference)
 if document.get('source_sha256') not in (None,source['sha256']):raise ValueError('Wrong reference source')
 if 'annotations' in document:
  selected_source=reference_source_id or case_id
  entries=[r for r in document.get('sources',[]) if r.get('id')==selected_source]
  if len(entries)!=1 or entries[0].get('source_sha256')!=source['sha256']:raise ValueError('Combined reference source mismatch')
  labels=[r for r in document['annotations'] if r.get('source_id')==selected_source]
 else:labels=document['frames']
 labels=[dict(r,visibility='uncertain' if r.get('visibility')=='unclear' else r.get('visibility')) for r in labels if start<=r['source_frame']<start+count]
 numbers=[r['source_frame'] for r in labels]
 if not labels or len(numbers)!=len(set(numbers)):raise ValueError('Missing or duplicate reference labels')
 for label in labels:
  if type(label['source_frame']) is not int or label['visibility'] not in ('visible','not_visible','uncertain'):raise ValueError('Invalid label')
  if label['visibility']=='visible':
   center=label.get('center')
   if not isinstance(center,list) or len(center)!=2 or not all(finite(v) and v>=0 for v in center):raise ValueError('Invalid reference center')
 bm={int(r['source_frame']):r for r in br}; cm={int(r['source_frame']):r for r in cr}
 before=Counter(); after=Counter(); details=[]; newcorrect=[]; newwrong=[]; lost=[]
 reviewed={r['source_frame'] for r in labels if r['visibility']!='uncertain'}
 for label in labels:
  n=label['source_frame']; bs,be=classify(bm[n],label); cs,ce=classify(cm[n],label)
  before[bs]+=1;after[cs]+=1
  if cs=='correct' and bs!='correct':newcorrect.append(n)
  if cs in ('wrong','false_presence') and bs!=cs:newwrong.append(n)
  if bs=='correct' and cs!='correct':lost.append(n)
  details.append({'source_frame':n,'visibility':label['visibility'],'before':bs,'after':cs,'before_error_pixels':be,'after_error_pixels':ce})
 def totals(c):return {k:c.get(k,0) for k in ('correct','wrong','missing','false_presence','absent_unknown','uncertain')}
 report={'schema':'frozen_anchored_recovery_comparison028','evaluated_at':datetime.now(timezone.utc).isoformat(),'case_id':case_id,
  'reference_kind':reference_kind,'source_sha256':source['sha256'],'source_start_frame':start,'processed_frames':count,'tolerance_pixels':20,
  'candidate_freeze':cmeta['postprocess']['candidate_freeze'],'before':totals(before),'after':totals(after),
  'added_current_points':added,'newly_correct_frames':newcorrect,'newly_wrong_frames':newwrong,'lost_correct_frames':lost,
  'unreviewed_added_frames':[n for n in added if n not in reviewed],
  'all_changes_reviewed':all(n in reviewed for n in added),'nonregression_scope':'Scored references only; unreviewed additions remain unvalidated',
  'all_protected_baseline_rows_unchanged':True,'passed_nonregression':not newwrong and not lost,'details':details,
  'evidence':initial,
  'limits':['Known exposed sources are development/regression evidence, not a new independent accuracy estimate.','Missing/uncertain labels never imply absence.','Reports current measured-center correctness, not possession/player identity or real-time throughput.']}
 if reference_kind=='reserved_official028':report['limits'][0]='One fixed300frame reserved sequence from a separately certified recorded-local game; foundation pretraining overlap remains unknown.'
 for r in report['evidence'].values():
  if record(r['path'])['sha256']!=r['sha256']:raise ValueError('Evaluation input changed')
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
 print(json.dumps({k:report[k] for k in ('case_id','before','after','newly_correct_frames','newly_wrong_frames','lost_correct_frames','unreviewed_added_frames','passed_nonregression')}))
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for n in ('baseline','candidate','reference','output'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--case-id',required=True);p.add_argument('--reference-sha256',required=True);p.add_argument('--reference-source-id');p.add_argument('--reference-kind',default='known_exposed')
 a=p.parse_args();evaluate(a.case_id,a.baseline,a.candidate,a.reference,a.reference_sha256,a.output,a.reference_source_id,a.reference_kind)
