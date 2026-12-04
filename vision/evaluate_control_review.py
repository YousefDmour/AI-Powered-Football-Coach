"""Offline validation of locked, blinded visible-foot-control review samples.

Review points never enter inference. Anonymous tracker IDs are matched only to
current measured player boxes; coverage and conditional precision stay separate.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

TEAMS=('team_a','team_b')
CATEGORIES={'visible_control','none','airborne','contested','keeper_hands','unclear'}


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def number(value,name):
    if isinstance(value,bool):raise ValueError(f'{name} must be numeric, not boolean')
    try:result=float(value)
    except (ValueError,TypeError,OverflowError) as error:raise ValueError(f'Invalid {name}') from error
    if not math.isfinite(result):raise ValueError(f'Nonfinite {name}')
    return result


def integer(value,name):
    result=number(value,name)
    if result!=int(result):raise ValueError(f'{name} must be integral')
    return int(result)


def when(value,name):
    if not isinstance(value,str):raise ValueError(f'{name} requires ISO timestamp')
    try:result=datetime.fromisoformat(value.replace('Z','+00:00'))
    except ValueError as error:raise ValueError(f'Invalid {name}') from error
    if result.tzinfo is None:raise ValueError(f'{name} requires timezone')
    return result


def _public_asset(root,relative,expected):
    if not isinstance(relative,str) or not relative or Path(relative).is_absolute():raise ValueError('Review asset must use a relative path')
    asset=(root/relative).resolve()
    if not asset.is_relative_to(root) or not asset.is_file():raise ValueError('Review asset escapes public folder or is missing')
    if not isinstance(expected,str) or digest(asset)!=expected:raise ValueError('Public review asset hash mismatch')


def manifest_data(path):
    path=Path(path).resolve();data=read_json(path)
    if data.get('schema')!='blind_control_review021' or data.get('version')!=1:raise ValueError('Unknown review manifest schema')
    sources={};samples={};seen=set()
    for raw in data['sources']:
        sid=raw['id']
        if not isinstance(sid,str) or not sid or sid in sources:raise ValueError('Duplicate/missing source id')
        s=dict(raw)
        for key in ('start_frame','count','width','height'):s[key]=integer(s[key],key)
        s['source_fps']=number(s['source_fps'],'source_fps')
        if s['start_frame']<0 or min(s['count'],s['width'],s['height'],s['source_fps'])<=0:raise ValueError('Invalid source geometry/window/FPS')
        if not isinstance(s['source_sha256'],str) or len(s['source_sha256'])!=64:raise ValueError('Invalid source hash')
        if 'video_sha256' in s:_public_asset(path.parent,s.get('video'),s['video_sha256'])
        sources[sid]=s
    for raw in data['samples']:
        key=raw['id'];sid=raw['source_id']
        if not isinstance(key,str) or not key or key in samples or sid not in sources:raise ValueError('Duplicate/unknown review sample')
        s=sources[sid];frame=integer(raw['source_frame'],'source_frame')
        if not s['start_frame']<=frame<s['start_frame']+s['count']:raise ValueError('Sample outside source window')
        if not math.isclose(number(raw['time_seconds'],'time_seconds'),frame/s['source_fps'],abs_tol=1e-6,rel_tol=0):raise ValueError('Sample timestamp mismatch')
        if (sid,frame) in seen:raise ValueError('Duplicate sampled source frame')
        for dimension in ('width','height'):
            if dimension in raw and integer(raw[dimension],dimension)!=s[dimension]:raise ValueError('Sample image geometry differs from source')
        if 'image_sha256' in raw:_public_asset(path.parent,raw.get('image'),raw['image_sha256'])
        for context in raw.get('context',[]):
            context_frame=integer(context['source_frame'],'context frame')
            if not s['start_frame']<=context_frame<s['start_frame']+s['count'] or not math.isclose(number(context['time_seconds'],'context time'),context_frame/s['source_fps'],abs_tol=1e-6,rel_tol=0):raise ValueError('Context source frame/time mismatch')
            if 'image_sha256' in context:_public_asset(path.parent,context.get('image'),context['image_sha256'])
        seen.add((sid,frame));samples[key]=dict(raw,source_frame=frame)
    if not sources or not samples:raise ValueError('Empty control review')
    return data,sources,samples


def _record(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=digest(path))


def _check(record):
    if digest(record['path'])!=record['sha256']:raise ValueError(f'Frozen input hash mismatch: {record["path"]}')


def _models(people,ball):
    result=[]
    for name,summary in [('person',people),('ball',ball)]:
        if not summary.get('model') or not summary.get('model_sha256'):raise ValueError(f'Missing {name} model provenance')
        entries=[(name,summary['model'],summary['model_sha256'])]
        for key in ('fusion_model','recovery_model'):
            if summary.get(key) is not None or summary.get(key+'_sha256') is not None:
                if not summary.get(key) or not summary.get(key+'_sha256'):raise ValueError('Incomplete model provenance')
                entries.append((key,summary[key],summary[key+'_sha256']))
        patch=summary.get('patch_recovery')
        if patch:
            entries.append(('classifier',patch['checkpoint'],patch['checkpoint_sha256']))
            if patch.get('configuration'):entries.append(('classifier_config',patch['configuration'],patch['configuration_sha256']))
        for extra in summary.get('auxiliary_models') or []:entries.append((extra['role'],extra['model'],extra['sha256']))
        for role,path,expected in entries:
            if digest(path)!=expected:raise ValueError(f'Model hash mismatch: {role}')
            result.append(dict(role=role,path=str(Path(path).resolve()),sha256=expected))
    return result


def _tracks(path,s,ball=False):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        required={'source_frame','time_seconds','state','x','y'} if ball else {'source_frame','time_seconds','track_id','team','x1','y1','x2','y2'}
        if not required.issubset(reader.fieldnames or []):raise ValueError('Current-schema CSV fields missing')
        rows=list(reader)
    groups=defaultdict(list);last=s['start_frame']-1;ids=set()
    for row in rows:
        frame=integer(row['source_frame'],'track frame')
        if not s['start_frame']<=frame<s['start_frame']+s['count'] or frame<last:raise ValueError('Unordered/out-of-range track frame')
        last=frame
        if not math.isclose(number(row['time_seconds'],'track time'),frame/s['source_fps'],abs_tol=1e-6,rel_tol=0):raise ValueError('Track timestamp mismatch')
        if ball:
            if row['state'] not in ('observed','pending','unknown'):raise ValueError('Projected ball states cannot establish visible control')
            if row['state']=='observed' and not (0<=number(row['x'],'ball x')<s['width'] and 0<=number(row['y'],'ball y')<s['height']):raise ValueError('Ball outside source image')
        else:
            l,t,r,b=(number(row[k],k) for k in ('x1','y1','x2','y2'))
            if not (0<=l<r<=s['width'] and 0<=t<b<=s['height']):raise ValueError('Person box outside source image')
            if row['track_id']:
                identity=(frame,row['track_id'])
                if identity in ids:raise ValueError('Duplicate anonymous player id in current frame')
                ids.add(identity)
        groups[frame].append(row)
    if ball and (list(groups)!=list(range(s['start_frame'],s['start_frame']+s['count'])) or any(len(v)!=1 for v in groups.values())):raise ValueError('Incomplete/duplicate ball timeline')
    return dict(groups)


def _runtime(spec,paths,rebuild=False,media=False):
    players,balls,timeline_path=(Path(paths[k]).resolve() for k in ('players_csv','ball_csv','timeline'))
    ps,bs=players.with_name('summary.json'),balls.with_name('summary.json');people,ball=read_json(ps),read_json(bs)
    for summary in (people,ball):
        for key,expected in [('source_sha256',spec['source_sha256']),('source_start_frame',spec['start_frame']),('processed_frames',spec['count'])]:
            if summary.get(key)!=expected:raise ValueError(f'Prediction source/window mismatch: {key}')
        if not math.isclose(number(summary['source_fps'],'summary fps'),spec['source_fps'],abs_tol=1e-6,rel_tol=0):raise ValueError('Prediction FPS mismatch')
    source=Path(ball['source']).resolve()
    if Path(people['source']).resolve()!=source or digest(source)!=spec['source_sha256']:raise ValueError('Source video changed')
    if people.get('stride')!=1 or Path(ball['cached_players_csv']).resolve()!=players:raise ValueError('Person/ball inference input mismatch')
    if media:
        import cv2
        cap=cv2.VideoCapture(str(source))
        try:
            if not cap.isOpened() or (int(cap.get(3)),int(cap.get(4)))!=(spec['width'],spec['height']) or not math.isclose(cap.get(cv2.CAP_PROP_FPS),spec['source_fps'],abs_tol=.001,rel_tol=0) or cap.get(cv2.CAP_PROP_FRAME_COUNT)<spec['start_frame']+spec['count']:raise ValueError('Source media geometry/FPS/window mismatch')
        finally:cap.release()
    people_rows=_tracks(players,spec);ball_rows=_tracks(balls,spec,True);timeline=read_json(timeline_path)
    if timeline.get('source_sha256')!=spec['source_sha256'] or timeline.get('possession_method')!='causal_visible_foot_control' or not math.isclose(number(timeline['fps'],'timeline fps'),spec['source_fps'],abs_tol=1e-6,rel_tol=0):raise ValueError('Timeline source/method/FPS mismatch')
    frames=timeline['frames']
    if [integer(f['source_frame'],'timeline frame') for f in frames]!=list(range(spec['start_frame'],spec['start_frame']+spec['count'])):raise ValueError('Timeline frame range mismatch')
    for row in frames:
        n=row['source_frame'];raw=ball_rows[n][0];point=row.get('ball');control=row.get('possession',{})
        if (raw['state']=='observed')!=(point is not None):raise ValueError('Timeline ball visibility differs from measured CSV')
        if point is not None and any(not math.isclose(number(point[k],k),number(raw[k],k),abs_tol=1e-6,rel_tol=0) for k in ('x','y')):raise ValueError('Timeline ball point differs from measured CSV')
        if control.get('team') not in (*TEAMS,'unknown'):raise ValueError('Invalid timeline control team')
        if control['team'] in TEAMS:
            found=[p for p in people_rows.get(n,[]) if p['track_id']==control.get('track_id')]
            if point is None or len(found)!=1 or found[0]['team']!=control['team']:raise ValueError('Assigned control lacks a current measured ball/player/team')
        elif control.get('track_id') is not None:raise ValueError('Unresolved control cannot assert an owner')
    from vision.control_profiles import validate_timeline_profile, profile_inventory
    selected_control_profile=validate_timeline_profile(timeline)
    controller_inventory=profile_inventory(timeline)
    if rebuild:
        from vision.video_dashboard import load_timeline
        rebuilt=load_timeline(players,balls,control_profile=selected_control_profile)
        if any(timeline.get(k)!=rebuilt.get(k) for k in ('frames','fps','source_sha256','possession_method','control_profile')):raise ValueError('Saved control predictions differ from current input reconstruction')
    files=dict(source=source,players_csv=players,ball_csv=balls,timeline=timeline_path,players_summary=ps,ball_summary=bs)
    context=balls.with_name('control_context.json')
    if context.exists():files['control_context']=context
    return dict(spec=spec,players=people_rows,frames={r['source_frame']:r for r in frames},files=files,models=_models(people,ball)+controller_inventory)


def freeze_predictions(manifest_file,run_sources,output):
    """Bind original media, summaries, actual CSVs, control JSON and model bytes."""
    _,sources,_=manifest_data(manifest_file)
    if set(run_sources)!=set(sources):raise ValueError('Prediction source inventory differs from review')
    result=dict(schema='visible_control_predictions021',review_manifest_sha256=digest(manifest_file),frozen_before_review=True,created_at=datetime.now(timezone.utc).isoformat(),sources=[],evaluator_sha256=digest(Path(__file__)))
    for sid,spec in sources.items():
        runtime=_runtime(spec,run_sources[sid],True,True)
        result['sources'].append(dict(id=sid,source_sha256=spec['source_sha256'],files={key:_record(p) for key,p in runtime['files'].items()},models=runtime['models']))
    for source in result['sources']:
        for record in [*source['files'].values(),*source['models']]:_check(record)
    write_new(output,result);return result


def _frozen(manifest_file,predictions_file):
    manifest,sources,samples=manifest_data(manifest_file);binding=read_json(predictions_file)
    if binding.get('schema')!='visible_control_predictions021' or binding.get('frozen_before_review') is not True or binding.get('review_manifest_sha256')!=digest(manifest_file):raise ValueError('Frozen prediction binding differs from review')
    when(binding.get('created_at'),'prediction freeze time');entries=binding['sources']
    if len(entries)!=len(sources) or {e['id'] for e in entries}!=set(sources):raise ValueError('Frozen source inventory mismatch')
    runtimes={}
    for entry in entries:
        sid=entry['id']
        if entry['source_sha256']!=sources[sid]['source_sha256']:raise ValueError('Frozen source hash mismatch')
        for record in [*entry['files'].values(),*entry['models']]:_check(record)
        runtime=_runtime(sources[sid],{k:entry['files'][k]['path'] for k in ('players_csv','ball_csv','timeline')})
        if {k:str(v) for k,v in runtime['files'].items()}!={k:str(Path(v['path']).resolve()) for k,v in entry['files'].items()} or runtime['models']!=entry['models']:raise ValueError('Frozen inference/model inventory changed')
        runtimes[sid]=runtime
    return manifest,sources,samples,binding,runtimes


def pending_status(manifest_file,predictions_file,output=None):
    _,sources,samples,binding,_=_frozen(manifest_file,predictions_file)
    result=dict(schema='visible_control_review_pending021',status='pending_independent_human_review',selected_samples=len(samples),reviewed_samples=0,metrics_available=False,sample_metrics=None,sources=[dict(id=k,source_sha256=v['source_sha256']) for k,v in sources.items()],review_manifest_sha256=digest(manifest_file),predictions_sha256=digest(predictions_file),frozen_at=binding['created_at'],limits='No reference labels have been supplied. Neither model predictions nor missing labels establish control accuracy.')
    if output is not None:write_new(output,result)
    return result


def _owner_point(point):
    if isinstance(point,dict):
        if set(point)!={'x','y'}:raise ValueError('Owner point requires x and y only')
        return number(point['x'],'owner point'),number(point['y'],'owner point')
    if isinstance(point,list) and len(point)==2:return tuple(number(v,'owner point') for v in point)
    raise ValueError('Invalid owner point')


def _labels(rows,samples,sources):
    if not isinstance(rows,list):raise ValueError('Annotations must be an array')
    result={}
    for row in rows:
        key=row.get('sample_id')
        if key not in samples or key in result:raise ValueError('Unknown/duplicate review sample')
        sample=samples[key];source=sources[sample['source_id']]
        if row.get('source_id')!=sample['source_id'] or integer(row.get('source_frame'),'review frame')!=sample['source_frame']:raise ValueError('Review source/frame mismatch')
        if row.get('category') not in CATEGORIES or row.get('team') not in (*TEAMS,'unknown') or not isinstance(row.get('no_controller'),bool) or row.get('blinded_at_label') is not True:raise ValueError('Invalid category/team/blind/none metadata')
        point=row.get('owner_point')
        if point is not None:
            x,y=_owner_point(point)
            if not (0<=x<source['width'] and 0<=y<source['height']):raise ValueError('Owner point outside source image')
        if row['category']=='visible_control' and (point is None or row['no_controller']):raise ValueError('Controller needs point and cannot assert no controller')
        when(row.get('reviewed_at'),'reviewed_at');result[key]=row
    if set(result)!=set(samples):raise ValueError('Incomplete review: missing labels cannot become negatives')
    return result


def _locked(review,sources,samples,manifest_sha,created_at):
    if review.get('schema')!='visible_control_review021' or review.get('review_manifest_sha256')!=manifest_sha:raise ValueError('Review schema/manifest hash mismatch')
    if review.get('review_phase') not in ('blind_locked','revealed'):raise ValueError('Draft reviews cannot establish accuracy')
    supplied=review.get('sources',[])
    if len(supplied)!=len(sources) or {r['id']:r['source_sha256'] for r in supplied}!={k:s['source_sha256'] for k,s in sources.items()}:raise ValueError('Review source hashes differ')
    reviewer=review.get('reviewer',{})
    if not isinstance(reviewer.get('id'),str) or not reviewer['id'].strip() or reviewer.get('type') not in ('human','assistant') or not isinstance(reviewer.get('independent'),bool) or reviewer.get('blinded') is not True:raise ValueError('Explicit reviewer type/independence/blinding required')
    verified=review.get('team_mapping_verified');legends=review.get('team_labels')
    if not isinstance(verified,dict) or set(verified)!=set(sources) or any(not isinstance(v,bool) for v in verified.values()):raise ValueError('Team-mapping verification must be explicit')
    if not isinstance(legends,dict) or set(legends)!=set(sources):raise ValueError('Independent team shirt legends required')
    for legend in legends.values():
        if any(not isinstance(legend.get(t),str) or not legend[t].strip() for t in TEAMS):raise ValueError('Both shirt-color team legends required')
    labels=_labels(review.get('annotations'),samples,sources)
    text=review.get('locked_review_json')
    if not isinstance(text,str) or hashlib.sha256(text.encode('utf-8')).hexdigest()!=review.get('locked_review_sha256'):raise ValueError('Locked review payload hash mismatch')
    locked=json.loads(text)
    # The byte-hashed commitment binds the review's source and lock scope,
    # not just its answers. Revealing later may change only outer phase/time.
    if any(locked.get(k)!=review.get(k) for k in ('schema','review_manifest_sha256','sources','locked_at')):
        raise ValueError('Review source/manifest/lock scope changed after blind lock')
    if (locked.get('review_phase')!='blind_locked' or 'reveal_exposed_at' not in locked
            or locked['reveal_exposed_at'] is not None):
        raise ValueError('Committed review was not blind when locked')
    if _labels(locked.get('annotations'),samples,sources)!=labels or any(locked.get(k)!=review.get(k) for k in ('reviewer','team_labels','team_mapping_verified')):raise ValueError('Review changed after blind lock')
    first=when(created_at,'prediction freeze');last=when(review.get('locked_at'),'locked_at')
    if first>last or any(not first<=when(r['reviewed_at'],'reviewed_at')<=last for r in labels.values()):raise ValueError('Labels must follow prediction freeze and precede lock')
    exposed=review.get('reveal_exposed_at')
    if review['review_phase']=='revealed':
        if when(exposed,'reveal_exposed_at')<last:raise ValueError('Predictions exposed before label lock')
    elif exposed is not None:raise ValueError('Blind-locked export cannot already expose predictions')
    return labels


def ratio(a,b):return a/b if b else None


def score_annotations(labels,runtimes,team_mapping_verified):
    counts=Counter();categories=Counter();details=[];per_source=defaultdict(Counter)
    for key,label in labels.items():
        sid=label['source_id'];n=label['source_frame'];runtime=runtimes[sid];prediction=runtime['frames'][n]['possession'];assigned=prediction['team'] in TEAMS
        category=label['category'];categories[category]+=1;c=Counter(reviewed=1,assigned=int(assigned));detail=dict(sample_id=key,source_id=sid,source_frame=n,category=category,prediction_team=prediction['team'],prediction_track_id=prediction.get('track_id'),model_assigned=assigned,owner_result='excluded',team_result='excluded',no_controller_result='excluded')
        if category=='visible_control':
            c['visible_control']+=1;x,y=_owner_point(label['owner_point'])
            matches=[r for r in runtime['players'].get(n,[]) if r['track_id'] and float(r['x1'])<=x<=float(r['x2']) and float(r['y1'])<=y<=float(r['y2'])]
            detail['owner_point_matching_ids']=[r['track_id'] for r in matches];c['controller_detector_miss']+=int(not matches)
            if len(matches)>1:c['owner_geometry_ambiguous']+=1;detail['owner_result']='ambiguous_geometry_excluded'
            else:
                result='abstain' if not assigned else 'correct' if matches and prediction['track_id']==matches[0]['track_id'] else 'wrong';c['owner_'+result]+=1;detail['owner_result']=result
            if team_mapping_verified[sid] and label['team'] in TEAMS:
                result='abstain' if not assigned else 'correct' if prediction['team']==label['team'] else 'wrong';c['team_'+result]+=1;detail['team_result']=result
            else:c['team_unverified_excluded']+=1
        elif category in ('none','airborne','contested') and label['no_controller']:
            result='false_assignment' if assigned else 'correct_abstention';c['confirmed_no_controller']+=1;c[result]+=1;detail['no_controller_result']=result
        elif category=='keeper_hands':c['keeper_hands_unsupported']+=1;c['keeper_hands_assigned']+=int(assigned)
        elif category=='unclear':c['unclear_excluded']+=1
        else:c['no_controller_unconfirmed_excluded']+=1
        counts.update(c);per_source[sid].update(c);details.append(detail)
    def metrics(c):
        result=dict(counts=dict(c),reviewed_samples=c['reviewed'],model_assignment_fraction=ratio(c['assigned'],c['reviewed']))
        for name in ('owner','team'):
            correct,wrong,abstain=(c[name+'_'+v] for v in ('correct','wrong','abstain'));denominator=correct+wrong+abstain
            result[name]=dict(scorable_samples=denominator,correct=correct,wrong=wrong,abstained=abstain,conditional_precision=ratio(correct,correct+wrong),decisive_coverage=ratio(correct+wrong,denominator),correct_recall_on_scorable_visible_control=ratio(correct,denominator))
        result['no_controller']=dict(confirmed_samples=c['confirmed_no_controller'],false_assignments=c['false_assignment'],correct_abstentions=c['correct_abstention'],false_assignment_rate=ratio(c['false_assignment'],c['confirmed_no_controller']))
        return result
    return dict(sample_metrics=metrics(counts),by_source={sid:metrics(c) for sid,c in per_source.items()},category_counts=dict(categories),details=details)


def evaluate(manifest_file,review_file,predictions_file,output=None):
    files=[Path(p).resolve() for p in (manifest_file,review_file,predictions_file)];hashes={str(p):digest(p) for p in files}
    manifest,sources,samples,binding,runtimes=_frozen(files[0],files[2]);review=read_json(files[1]);labels=_locked(review,sources,samples,digest(files[0]),binding['created_at'])
    result=score_annotations(labels,runtimes,review['team_mapping_verified']);reviewer=review['reviewer']
    result.update(schema='visible_control_review_evaluation021',evaluator_sha256=digest(Path(__file__)),reviewer=reviewer,evidence_classification='independent_blinded_human_review_sample' if reviewer['type']=='human' and reviewer['independent'] else 'assistant_or_nonindependent_development_review_only',labeling_blinded=True,predictions_revealed_after_lock=review['review_phase']=='revealed',sampling_policy=manifest.get('selection_policy'),source_hashes={k:s['source_sha256'] for k,s in sources.items()},input_sha256=hashes,global_match_accuracy_established=False,official_possession_accuracy_established=False,temporally_independent_samples_assumed=False,limits='Small reviewed sample only. Conditional precision excludes abstentions; coverage is not accuracy. Overlapping player boxes are excluded from owner scoring. Keeper hands/unclear are not foot-control ground truth. Clips are separate; tracker IDs are not player identities.')
    for path,expected in hashes.items():
        if digest(path)!=expected:raise ValueError('Review inputs changed while evaluating')
    for entry in binding['sources']:
        for record in [*entry['files'].values(),*entry['models']]:_check(record)
    if output is not None:write_new(output,result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    freeze=sub.add_parser('freeze');freeze.add_argument('--manifest',type=Path,required=True);freeze.add_argument('--runs',type=Path,required=True);freeze.add_argument('--output',type=Path,required=True)
    for command in ('pending','score'):
        p=sub.add_parser(command);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
        if command=='score':p.add_argument('--review',type=Path,required=True)
    a=parser.parse_args(argv)
    if a.command=='freeze':result=freeze_predictions(a.manifest,read_json(a.runs),a.output)
    elif a.command=='pending':result=pending_status(a.manifest,a.predictions,a.output)
    else:result=evaluate(a.manifest,a.review,a.predictions,a.output)
    print(json.dumps({k:result[k] for k in ('status','metrics_available','evidence_classification','sample_metrics') if k in result},ensure_ascii=False))

if __name__=='__main__':main()
