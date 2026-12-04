"""Research-only cached replay of the persistent-head abstention hypothesis."""
import argparse,csv,hashlib,json
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path

from vision.evaluate_ball import evaluate


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def validate_record(record):
    if digest(record['path'])!=record['sha256']:raise ValueError('Changed cached input: '+record['path'])


POSE_INDEX = {}
POSE_CACHE_RECORD = {}

def apply_case(case, output, *, score=True):
    import pandas as pd
    from vision.head_pose_guard import HeadPoseGuard
    for key in ('summary','ball_tracks','source','player_tracks','player_summary'):
        if case.get(key):validate_record(case[key])
    if score:validate_record(case['reference'])
    meta=read(case['summary']['path']);source_hash=digest(case['source']['path'])
    if meta['source_sha256']!=source_hash:raise ValueError('Ball source mismatch')
    person_meta=read(case['player_summary']['path'])
    if person_meta.get('source_sha256')!=source_hash:raise ValueError('Unverified player source')
    start,count=case['source_start_frame'],case['processed_frames'];fps=case['source_fps']
    if (meta['source_start_frame'],meta['processed_frames'],meta['source_fps'])!=(start,count,fps):raise ValueError('Wrong source window')
    if (person_meta.get('source_start_frame',0),person_meta['processed_frames'],person_meta['source_fps'])!=(start,count,fps):raise ValueError('Wrong person window')
    with open(case['ball_tracks']['path'],encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
    if [int(r['source_frame']) for r in rows]!=list(range(start,start+count)):raise ValueError('Nonconsecutive ball frames')
    people=defaultdict(list)
    with open(case['player_tracks']['path'],encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            frame=int(row['source_frame'])
            if not start<=frame<start+count or abs(float(row['time_seconds'])-frame/fps)>1e-6:raise ValueError('Wrong person frame/time')
            for key in ('x1','y1','x2','y2'):row[key]=float(row[key])
            people[frame].append(row)
    cuts=set(meta.get('scene_cuts',[]))|set(person_meta.get('scene_cuts',[]))
    tracker=HeadPoseGuard(fps);proposed=[];changes=[]
    for row in rows:
        frame=int(row['source_frame']);observation=dict(row)
        for key in ('x','y','confidence'):observation[key]=float(row[key]) if row.get(key) else None
        result=tracker.update(frame,observation,people[frame],POSE_INDEX.get((case['id'],frame),{}),cut=frame in cuts)
        if tracker.last['v1_applied'] and (case['id'],frame) not in POSE_INDEX:
            raise ValueError('Missing current pose measurement for a persistent V1 suspect')
        changed=(result['state'],result.get('x'),result.get('y'))!=(observation['state'],observation['x'],observation['y'])
        if changed:
            if observation['state']!='observed' or result['state']!='unknown' or result.get('x') is not None or result.get('y') is not None:
                raise ValueError('Filter generated or changed a measured position')
            changes.append({'source_frame':frame,'before':observation,'after':result,'diagnostic':tracker.last})
        proposed.append({key:result.get(key,row.get(key)) for key in fields})
    output=Path(output);output.mkdir(parents=True)
    csv_path=output/'ball_tracks.csv'
    with csv_path.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(proposed)
    record={'id':case['id'],'processed_frames':count,'source_sha256':source_hash,'withheld_frames':len(changes),
        'changes':changes,'current_points_added':0,'prototype_profile':tracker.profile(),
        'input_records':{key:case[key] for key in ('summary','ball_tracks','source','player_tracks','player_summary','reference') if case.get(key)},
        'candidate_csv_sha256':digest(csv_path),'pose_cache_record':POSE_CACHE_RECORD}
    if score:
        reference=read(case['reference']['path'])
        if case['reference_kind']=='assistant_ball024':
            labels=[r for r in reference['annotations'] if r['source_id']==case['reference_source_id']]
        else:labels=reference['frames']
        if reference.get('source_sha256') not in (None,source_hash):raise ValueError('Wrong reference source')
        if any(not start<=r['source_frame']<start+count for r in labels):raise ValueError('Reference outside source window')
        before=evaluate(pd.read_csv(case['ball_tracks']['path']),labels);after=evaluate(pd.read_csv(csv_path),labels)
        a={r['source_frame']:r for r in before['details']};b={r['source_frame']:r for r in after['details']}
        lost=[n for n in a if a[n]['prediction_state']=='observed' and a[n]['visibility']=='visible' and a[n]['center_error_pixels']<=20 and b[n]['prediction_state']!='observed']
        record.update(before=before,after=after,lost_reviewed_correct_centers=lost,nonregression_passed=not lost)
    (output/'evaluation.json').write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
    return record


def run(inventory, pose_cache, output):
    from vision.head_pose_guard import HeadPoseGuard
    inventory,output=Path(inventory).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve earlier prototype evaluations')
    document=read(inventory);load_pose_cache(pose_cache,document);cases=[c for c in document['cases'] if c['provenance_strict'] and c['reference_count']>0 and c.get('player_tracks')]
    output.mkdir(parents=True)
    records={}
    for case in [document['development'],*cases]:
        result=apply_case(case,output/case['id'],score=case['id']!='sngs080')
        records[case['id']]=result
        print(case['id'],json.dumps({'withheld':result['withheld_frames'],'lost_correct':result.get('lost_reviewed_correct_centers'),'before':{k:v for k,v in result.get('before',{}).items() if k not in ('details','limits')},'after':{k:v for k,v in result.get('after',{}).items() if k not in ('details','limits')}}),flush=True)
    report={'schema':'anatomical_head_cached_pilot026','evaluated_at':datetime.now(timezone.utc).isoformat(),
        'prototype_profile':HeadPoseGuard(25).profile(),'inventory_sha256':digest(inventory),'pose_cache_record':POSE_CACHE_RECORD,
        'cases':{key:{k:v for k,v in row.items() if k!='changes'} for key,row in records.items()},
        'regression_passed':all(row.get('nonregression_passed',True) for row in records.values()),
        'new_neural_inference':False,'production_pipeline_changed':False,
        'limits':'Research only. Exposed known sources; no independent/new-match accuracy. This candidate withholds observations and cannot improve ball recall or create new centers. No source/model/reference modified.'}
    (output/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report


def load_pose_cache(path, inventory):
    global POSE_INDEX, POSE_CACHE_RECORD
    payload=read(path)
    from vision.head_pose_guard import POSE_MODEL_SHA256
    if payload['model_sha256']!=POSE_MODEL_SHA256 or digest(payload['model_path'])!=POSE_MODEL_SHA256:
        raise ValueError('Wrong pose checkpoint')
    if digest(payload['code_path'])!=payload['code_sha256'] or digest(payload['request_path'])!=payload['request_sha256']:
        raise ValueError('Changed observer code/request')
    known={c['id']:c for c in [inventory['development'],*inventory['cases']]}
    requests={r['id']:r for r in read(payload['request_path'])['cases']}
    if len(requests)!=len(payload['observations']):raise ValueError('Missing or duplicate pose requests')
    index={};seen=set()
    for item in payload['observations']:
        case=item['case'];sid=case['source_id'];n=case['source_frame'];track=case['track_id']
        if case!=requests[case['id']] or case['id'] in seen:raise ValueError('Wrong pose request binding')
        seen.add(case['id']);source=known[sid]
        if item['source_sha256']!=source['source']['sha256'] or case['source_sha256']!=source['source']['sha256']:
            raise ValueError('Wrong pose source')
        if case['player_csv_sha256']!=source['player_tracks']['sha256'] or case['ball_csv_sha256']!=source['ball_tracks']['sha256']:
            raise ValueError('Pose input CSV mismatch')
        if item['opencv_position_before_read']!=n or item['opencv_position_after_read']!=n+1:
            raise ValueError('Stale pose frame')
        current={'source_frame':n,'track_id':track,'model_sha256':payload['model_sha256'],'poses':[
            {'bbox':r['bbox_global_xyxy'],'confidence':r['box_confidence'],'keypoints_xy':r['keypoints_global_xy'],'keypoints_conf':r['keypoint_confidences']} for r in item['instances']]}
        slot=index.setdefault((sid,n),{})
        if track in slot:raise ValueError('Duplicate pose association')
        slot[track]=current
    POSE_INDEX=index
    POSE_CACHE_RECORD={'path':str(Path(path).resolve()),'sha256':digest(path),'observer_sha256':payload['code_sha256'],
        'request_sha256':payload['request_sha256'],'model_sha256':payload['model_sha256'],'current_observations':len(seen),
        'pose_inference_cases':sorted({sid for sid,_ in index})}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--pose-cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.inventory,a.pose_cache,a.output)

