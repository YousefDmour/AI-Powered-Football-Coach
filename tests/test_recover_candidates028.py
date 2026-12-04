"""Synthetic source-bound cache integration for the opt-in028 adapter.

No football reference labels or neural inference are used. Tiny pinned model
files are provenance fixtures only; injected context writers perform no inference.
"""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision import recover_candidates028 as module
from vision.anchored_candidate_recovery028 import AnchoredCandidateRecovery
from vision.head_pose_guard import HeadPoseGuard


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rec(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=digest(path),bytes=path.stat().st_size)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    Path(path).write_text(json.dumps(value,allow_nan=False),encoding='utf-8')


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path,values,fields=None):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(values[0]))
        writer.writeheader();writer.writerows(values)


def cand(x,confidence=.6):
    return dict(bbox=[x-5.,95.,x+5.,105.],confidence=confidence)


def refresh_capture(data):
    receipt=read(data['receipt'])
    receipt['artifacts']['detector_calls.json']=rec(data['calls'])
    receipt['artifacts']['source_frame_index.json']=rec(data['index'])
    receipt['artifacts']['ball_tracks.csv']=rec(data['raw_ball'])
    write(data['receipt'],receipt)


def refresh_filtered(data):
    summary=read(data['ball'].with_name('summary.json'))
    summary['ball_tracks_sha256']=digest(data['ball'])
    summary['csv_sha256']=digest(data['ball'])
    write(data['ball'].with_name('summary.json'),summary)


def fixture(tmp_path,monkeypatch):
    start,count,fps=4,6,25.
    source=tmp_path/'source.avi'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),fps,(320,240))
    assert writer.isOpened()
    try:
        for n in range(start+count+2):
            image=np.full((240,320,3),10+11*n,np.uint8)
            image[150:210,200:300]=(30+n*3,50+n*4,80+n*5)
            writer.write(image)
    finally: writer.release()
    decoded={};capture=cv2.VideoCapture(str(source))
    try:
        for n in range(start+count+2):
            ok,image=capture.read();assert ok
            if start<=n<start+count: decoded[n]=image
    finally: capture.release()
    people_dir,raw_dir,filtered_dir,capture_dir=[tmp_path/name for name in ('people','raw','filtered026','capture')]
    for path in (people_dir,raw_dir,filtered_dir,capture_dir): path.mkdir()
    people=people_dir/'tracks.csv';raw_ball=raw_dir/'ball_tracks.csv';ball=filtered_dir/'ball_tracks.csv'
    person_rows=[];raw_rows=[];filtered=[]
    for offset in range(count):
        n=start+offset;x=100.+10*offset
        person_rows.append(dict(source_frame=str(n),time_seconds=str(n/fps),track_id='0:9',team='team_b',x1='220.0',y1='130.0',x2='280.0',y2='230.0'))
        observed=offset in (0,1,4,5)
        original=dict(source_frame=str(n),time_seconds=str(n/fps),state='observed' if observed else 'unknown',
          x=f'{x:.4f}' if observed else '',y='100.0000' if observed else '',confidence='.8000' if observed else '',
          bbox=json.dumps(cand(x)['bbox']) if observed else '',origin='frozen_original' if observed else '',
          candidate_count='0017',search='association_verified',raw_note='keep="quoted", Arabic: كرة',fraction='000.500')
        raw_rows.append(original)
        current=dict(original,head_filter_applied='0',head_filter_reason='')
        if offset==4:
            current.update(state='unknown',x='',y='',confidence='',bbox='',head_filter_applied='1',head_filter_reason='persistent_anatomical_head_attachment_suspect')
        filtered.append(current)
    write_rows(people,person_rows);write_rows(raw_ball,raw_rows);write_rows(ball,filtered)
    paths={}
    for role in ('person','primary','fusion','auxiliary'):
        paths[role]=tmp_path/(role+'.pt');paths[role].write_bytes(('dummy pinned '+role+' model; no inference').encode())
    shared=dict(source=str(source.resolve()),source_sha256=digest(source),source_start_frame=start,processed_frames=count,source_fps=fps,scene_cuts=[])
    person_summary=dict(shared,stride=1,model=str(paths['person'].resolve()),model_sha256=digest(paths['person']))
    write(people.with_name('summary.json'),person_summary)
    raw_summary=dict(shared,model=str(paths['primary'].resolve()),model_sha256=digest(paths['primary']),
      fusion_model=str(paths['fusion'].resolve()),fusion_model_sha256=digest(paths['fusion']),
      additional_recovery=dict(model=str(paths['auxiliary'].resolve()),model_sha256=digest(paths['auxiliary'])),
      auxiliary_models=[dict(role='additional_ball_recovery_019',model=str(paths['auxiliary'].resolve()),sha256=digest(paths['auxiliary']))],
      cached_players_csv=str(people.resolve()),cached_players_sha256=digest(people),ball_tracks_sha256=digest(raw_ball))
    write(raw_ball.with_name('summary.json'),raw_summary)
    protocol=tmp_path/'protocol.json';write(protocol,{'schema':'synthetic_test_protocol','parameters':'rule stays in actual pure core'})
    monkeypatch.setattr(module,'PROTOCOL',protocol)
    monkeypatch.setattr(module,'PROTOCOL_SHA256',digest(protocol))
    head_freeze=tmp_path/'head_freeze.json';write(head_freeze,{'synthetic':'head baseline lineage only'})
    monkeypatch.setattr(module,'HEAD_FREEZE_SHA256',digest(head_freeze))
    head_code=module.ROOT/'vision/filter_ball_heads.py'
    monkeypatch.setattr(module,'HEAD_FILTER_SHA256',digest(head_code))
    head_inputs={'players_csv':rec(people),'players_summary':rec(people.with_name('summary.json')),'ball_csv':rec(raw_ball),'ball_summary':rec(raw_ball.with_name('summary.json'))}
    post=dict(profile_name='accepted_research026_current_pose_cache_postprocess',profile=HeadPoseGuard.profile(),code=rec(head_code),candidate_freeze=rec(head_freeze),input_files=head_inputs)
    summary=dict(raw_summary,ball_tracks_sha256=digest(ball),csv_sha256=digest(ball),postprocess=post,
       upstream=dict(input_files=head_inputs),state_counts={'observed':3,'unknown':3},observed_frames=3,unknown_frames=3,
       wall_seconds=120.,processing_fps=99.,timing={'old':'not new runtime'},postprocess_wall_seconds=8.)
    write(ball.with_name('summary.json'),summary)
    old_context=dict(shared,players_sha256=digest(people),ball_sha256=digest(ball),records=[],old_filtered_context=True)
    write(ball.with_name('control_context.json'),old_context)
    inventory={str(paths[role].resolve()):dict(rec(paths[role]),role=role) for role in ('primary','fusion','auxiliary')}
    frame_records=[];calls=[]
    for n,image in decoded.items():
        h=hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
        frame_records.append(dict(source_frame=n,frame_bgr_sha256=h,opencv_position_before_read=n,opencv_position_after_read=n+1))
        for scale,confidence in ((960,.6),(1280,.4)):
            model=inventory[str(paths['primary'].resolve())]
            calls.append(dict(call_index=len(calls),source_frame=n,emitted_at_frame=n,deferred_history=False,
              frame_bgr_sha256=h,frame_shape_hwc=[240,320,3],detector_image_bgr_sha256=h,detector_image_shape_hwc=[240,320,3],
              model=deepcopy(model),imgsz=scale,ball_class=0,crop=None,edge_guard=True,succeeded=True,
              regular_candidates=[cand(100.+10*(n-start),confidence)],raw_candidates=[cand(100.+10*(n-start),confidence)],closeup_candidates=[],off_pitch_candidates=[],
              closeup_pool_requested=True,off_pitch_pool_requested=True))
    calls_path=capture_dir/'detector_calls.json';write(calls_path,dict(schema='actual_detector_call_flow027',model_inventory=inventory,calls=calls))
    index_path=capture_dir/'source_frame_index.json'
    write(index_path,dict(metadata=dict(source=rec(source),source_start_frame=start,processed_frames=count,source_fps=fps,frame_shape_hwc=[240,320,3]),frames=frame_records))
    receipt_path=capture_dir/'receipt.json'
    write(receipt_path,dict(status='verified_measurements028',ground_truth_coordinates_loaded=False,detect_callable_restored=True,neural_selection_or_filter_policy_changed=False,
      models=inventory,inputs={'source':rec(source),'raw_ball_summary':rec(raw_ball.with_name('summary.json'))},
      artifacts={'detector_calls.json':rec(calls_path),'source_frame_index.json':rec(index_path),'ball_tracks.csv':rec(raw_ball)}))
    freeze=tmp_path/'freeze.json'
    write(freeze,dict(schema='FINAL028V1',no_inference_authorized=False,candidate_profile=AnchoredCandidateRecovery.profile(),
       files={name:rec(module.ROOT/name) for name in ('vision/recover_candidates028.py','vision/anchored_candidate_recovery028.py','vision/filter_ball_heads.py','vision/head_attachment.py','vision/head_pose_guard.py','vision/control_context.py','vision/evaluate_control_review.py','experiments/ball/capture_candidate_flow027.py','project_paths.py')},models={role:rec(path) for role,path in paths.items()}))
    receipt=read(receipt_path);receipt['inputs']['candidate_freeze']=rec(freeze);write(receipt_path,receipt)
    # Avoid runtime selection/imports in fake context tests; the writer is injected.
    import vision.filter_ball_heads as head_module
    monkeypatch.setattr(head_module,'_prepare_runtime',lambda:None)
    return dict(source=source,players=people,ball=ball,raw_ball=raw_ball,calls=calls_path,index=index_path,receipt=receipt_path,
                freeze=freeze,freeze_sha=digest(freeze),models=paths,start=start,count=count,fps=fps,decoded=decoded,
                protocol=protocol,head_freeze=head_freeze,original_fields=list(filtered[0]))


def prepare(data,**overrides):
    values=dict(players_csv=data['players'],ball_csv=data['ball'],calls_path=data['calls'],freeze_path=data['freeze'],freeze_sha256=data['freeze_sha'])
    values.update(overrides);return module.prepare(**values)


def run(data,output,**kwargs):
    return module.run(data['players'],data['ball'],data['calls'],output,data['freeze'],data['freeze_sha'],**kwargs)


def fresh_context(data,calls):
    def build(people,ball,model,output):
        calls.append((people,ball,model,output))
        assert Path(people).resolve()==data['players'].resolve()
        assert Path(model).resolve()==data['models']['person'].resolve()
        assert Path(ball).resolve()!=data['ball'].resolve()
        assert [r['source_frame'] for r in rows(ball) if r['candidate_recovery028_applied']=='1']==['6','7']
        write(output,dict(source_sha256=digest(data['source']),source_start_frame=data['start'],processed_frames=data['count'],
              players_sha256=digest(people),ball_sha256=digest(ball),model_sha256=digest(model),records=[],new_recovered_context=True))
    return build


def test_preparation_decodes_nonzero_original_source_and_binds_every_current_scale(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);state=prepare(data)
    assert (state['start'],state['count'],state['fps'])==(4,6,25)
    assert set(state['current'])==set(range(4,10))
    assert all(set(v)=={960,1280} for v in state['current'].values())
    assert state['observations'][4]['x']==100 and state['observations'][8]['x'] is None


def test_skip_context_recovery_preserves_original_observed_head_and_all_other_columns(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch)
    before={p:p.read_bytes() for p in (data['source'],data['players'],data['ball'],data['raw_ball'],data['calls'],data['receipt'],data['ball'].with_name('control_context.json'))}
    original=rows(data['ball']);output=tmp_path/'new_derived'
    result=run(data,output,skip_context=True);after=rows(output/'ball_tracks.csv')
    assert result['postprocess']['status']=='verified_derivation'
    assert result['postprocess']['recovered_frames']==[6,7]
    assert [r['candidate_recovery028_applied'] for r in after]==['0','0','1','1','0','0']
    assert list(after[0])==list(original[0])+['candidate_recovery028_applied','candidate_recovery028_reason']
    for i in (0,1,4,5): assert {k:after[i][k] for k in original[i]}==original[i]
    for i in (2,3):
        changed={'state','x','y','confidence','bbox','origin'}
        assert all(after[i][k]==v for k,v in original[i].items() if k not in changed)
        assert after[i]['state']=='observed' and float(after[i]['x'])==100+10*i
        assert after[i]['candidate_recovery028_reason']=='anchored_current_primary_pair'
    assert after[4]['state']=='unknown' and after[4]['head_filter_applied']=='1'
    assert all(p.read_bytes()==value for p,value in before.items())
    assert not (output/'control_context.json').exists()
    summary=read(output/'summary.json')
    assert summary['ball_tracks_sha256']==summary['csv_sha256']==digest(output/'ball_tracks.csv')
    assert summary['state_counts']=={'observed':5,'unknown':1}
    assert summary['observed_frames']==5 and summary['unknown_frames']==1
    assert summary['upstream_head_filter026']['historical_timing']['processing_fps']==99
    assert 'processing_fps' not in summary and 'wall_seconds' not in summary
    assert json.loads(json.dumps(result))==summary


def test_default_builds_new_context_bound_to_recovered_csv_and_never_copies_old_context(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);calls=[];output=tmp_path/'with_context'
    result=run(data,output,context_builder=fresh_context(data,calls))
    assert len(calls)==1
    context=read(output/'control_context.json')
    assert context['new_recovered_context'] and 'old_filtered_context' not in context
    assert context['ball_sha256']==digest(output/'ball_tracks.csv')!=digest(data['ball'])
    assert result['postprocess']['control_context']['sha256']==digest(output/'control_context.json')
    assert result['postprocess']['context_policy']=='recomputed_from_recovered_current_points'


def test_existing_output_rejected_before_preparation_or_changes(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);output=tmp_path/'existing';output.mkdir();sentinel=output/'keep.txt';sentinel.write_bytes(b'keep')
    monkeypatch.setattr(module,'prepare',lambda *a,**k:pytest.fail('Existing output must reject before prepare'))
    with pytest.raises(FileExistsError): run(data,output,skip_context=True)
    assert sentinel.read_bytes()==b'keep'


def test_skip_context_is_explicit_and_does_not_invoke_a_builder(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch)
    result=run(data,tmp_path/'no_context',skip_context=True,context_builder=lambda *a:pytest.fail('Explicit skip must not measure context'))
    assert result['postprocess']['context_policy']=='explicitly_skipped'


@pytest.mark.parametrize('failure', ['raises','missing_file','wrong_hash'])
def test_context_failures_are_preserved_with_failed_status_and_unmodified_inputs(tmp_path,monkeypatch,failure):
    data=fixture(tmp_path,monkeypatch);output=tmp_path/'failed_context'
    before={p:p.read_bytes() for p in (data['players'],data['ball'],data['raw_ball'])}
    def builder(players,ball,model,path):
        if failure=='raises': raise RuntimeError('synthetic context error')
        if failure=='missing_file': return None
        write(path,dict(source_sha256=digest(data['source']),source_start_frame=4,processed_frames=6,
              players_sha256=digest(players),ball_sha256='0'*64,records=[]))
    with pytest.raises((RuntimeError,ValueError,FileNotFoundError)):
        run(data,output,context_builder=builder)
    result=read(output/'summary.json')
    assert result['postprocess']['status']=='failed_preserved'
    assert result['postprocess']['error']['message']
    assert (output/'ball_tracks.csv').is_file() and (output/'recovery_audit.json').is_file()
    assert all(p.read_bytes()==b for p,b in before.items())


def test_input_model_mutation_during_context_rejects_final_publication(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);output=tmp_path/'mutated_input';calls=[]
    good=fresh_context(data,calls)
    def builder(*args):
        good(*args)
        data['models']['person'].write_bytes(b'model changed during derivation')
    with pytest.raises(ValueError,match='SHA256'):
        run(data,output,context_builder=builder)
    assert read(output/'summary.json')['postprocess']['status']=='failed_preserved'


def test_alternate_call_argument_is_not_trusted_just_because_canonical_file_is_bound(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch)
    payload=read(data['calls']);payload['calls'][4]['regular_candidates']=[]
    alternate=data['calls'].with_name('alternate_calls.json');write(alternate,payload)
    with pytest.raises(ValueError,match='[Uu]nbound|capture'):
        prepare(data,calls_path=alternate)


def test_self_consistent_forged_source_index_still_fails_actual_source_decode(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch)
    index=read(data['index']);old=index['frames'][0]['frame_bgr_sha256'];wrong='0'*64
    index['frames'][0]['frame_bgr_sha256']=wrong;write(data['index'],index)
    payload=read(data['calls'])
    for c in payload['calls']:
        if c['frame_bgr_sha256']==old:
            c['frame_bgr_sha256']=wrong;c['detector_image_bgr_sha256']=wrong
    write(data['calls'],payload);refresh_capture(data)
    with pytest.raises(ValueError,match='pixels differ'):
        prepare(data)


@pytest.mark.parametrize('field,new_value', [('x','101.0000'),('confidence','.9000'),('origin','forged_baseline'),('raw_note','changed')])
def test_hash_refreshed_filtered_baseline_cannot_rewrite_raw_observed_columns(tmp_path,monkeypatch,field,new_value):
    data=fixture(tmp_path,monkeypatch);table=rows(data['ball']);table[0][field]=new_value
    write_rows(data['ball'],table);refresh_filtered(data)
    with pytest.raises(ValueError,match='modified an original'):
        prepare(data)


def test_head_filter_can_only_clear_a_raw_observation_not_invent_one(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);table=rows(data['ball'])
    table[2].update(state='unknown',x='',y='',confidence='',bbox='',head_filter_applied='1',head_filter_reason='persistent_anatomical_head_attachment_suspect')
    write_rows(data['ball'],table);refresh_filtered(data)
    with pytest.raises(ValueError,match='removed a non-observation'):
        prepare(data)


@pytest.mark.parametrize('case', ['wrong_profile','wrong_code','wrong_head_freeze','wrong_players_lineage'])
def test_filtered_head_policy_and_player_lineage_must_match(tmp_path,monkeypatch,case):
    data=fixture(tmp_path,monkeypatch);summary=read(data['ball'].with_name('summary.json'))
    hp=summary['postprocess']
    if case=='wrong_profile': hp['profile']['minimum_face_span_pixels']=7
    elif case=='wrong_code': hp['code']['sha256']='0'*64
    elif case=='wrong_head_freeze': hp['candidate_freeze']['sha256']='0'*64
    elif case=='wrong_players_lineage': hp['input_files']['players_csv']['sha256']='0'*64
    write(data['ball'].with_name('summary.json'),summary)
    with pytest.raises(ValueError): prepare(data)


@pytest.mark.parametrize('kind', ['duplicate_scale','missing_scale','deferred_primary','wrong_class','missing_edge_guard','wrong_frame_hash','roi_pixels','wrong_call_model','invented_regular'])
def test_candidate_capture_binding_and_current_scale_negatives(tmp_path,monkeypatch,kind):
    data=fixture(tmp_path,monkeypatch);payload=read(data['calls']);cs=payload['calls']
    if kind=='duplicate_scale':
        extra=deepcopy(cs[0]);extra['call_index']=len(cs);cs.append(extra)
    elif kind=='missing_scale':
        cs.pop(1)
        for i,c in enumerate(cs): c['call_index']=i
    elif kind=='deferred_primary':
        cs[0]['emitted_at_frame']=5;cs[0]['deferred_history']=True
    elif kind=='wrong_class': cs[0]['ball_class']=32
    elif kind=='missing_edge_guard': cs[0]['edge_guard']=False
    elif kind=='wrong_frame_hash': cs[0]['frame_bgr_sha256']='1'*64
    elif kind=='roi_pixels': cs[0]['detector_image_bgr_sha256']='1'*64
    elif kind=='wrong_call_model': cs[0]['model']['sha256']='1'*64
    elif kind=='invented_regular': cs[0]['regular_candidates'][0]['bbox'][0]+=1
    write(data['calls'],payload);refresh_capture(data)
    with pytest.raises(ValueError): prepare(data)


def test_fusion_and_deferred_auxiliary_pools_never_supply_missing_primary_evidence(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);payload=read(data['calls']);receipt=read(data['receipt'])
    template=deepcopy(next(c for c in payload['calls'] if c['source_frame']==6))
    for c in payload['calls']:
        if c['source_frame']==6: c['regular_candidates']=[];c['raw_candidates']=[]
    for role,emission in [('fusion',6),('auxiliary',7)]:
        extra=deepcopy(template);extra['call_index']=len(payload['calls'])
        extra['model']=next(deepcopy(m) for m in receipt['models'].values() if m['role']==role)
        extra['emitted_at_frame']=emission;extra['deferred_history']=emission>6
        payload['calls'].append(extra)
    write(data['calls'],payload);refresh_capture(data)
    result=run(data,tmp_path/'current_only',skip_context=True)
    assert result['postprocess']['recovered_frames']==[7]
    assert rows(tmp_path/'current_only/ball_tracks.csv')[2]['state']=='unknown'


@pytest.mark.parametrize('key,value', [('ground_truth_coordinates_loaded',True),('neural_selection_or_filter_policy_changed',True),('detect_callable_restored',False),('status','failed_preserved')])
def test_unverified_or_modified_capture_receipt_rejected(tmp_path,monkeypatch,key,value):
    data=fixture(tmp_path,monkeypatch);receipt=read(data['receipt']);receipt[key]=value;write(data['receipt'],receipt)
    with pytest.raises(ValueError): prepare(data)


@pytest.mark.parametrize('case', ['missing_policy_file','wrong_profile','not_final','inference_disallowed','model_not_frozen'])
def test_candidate_freeze_cannot_omit_policy_or_models_and_must_be_final(tmp_path,monkeypatch,case):
    data=fixture(tmp_path,monkeypatch);freeze=read(data['freeze'])
    if case=='missing_policy_file': freeze['files'].pop('vision/anchored_candidate_recovery028.py')
    elif case=='wrong_profile': freeze['candidate_profile']['maximum_anchor_age_seconds']=.25
    elif case=='not_final': freeze['schema']='draft028'
    elif case=='inference_disallowed': freeze['no_inference_authorized']=True
    elif case=='model_not_frozen': freeze['models'].pop('primary')
    write(data['freeze'],freeze);data['freeze_sha']=digest(data['freeze'])
    receipt=read(data['receipt']);receipt['inputs']['candidate_freeze']=rec(data['freeze']);write(data['receipt'],receipt)
    with pytest.raises(ValueError): prepare(data)


def test_protocol_file_mutation_rejected_before_derivation(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);data['protocol'].write_bytes(b'changed protocol')
    output=tmp_path/'must_not_publish'
    with pytest.raises(ValueError): run(data,output,skip_context=True)
    assert not output.exists()


def test_old_verified_027_capture_is_accepted_only_with_pinned_generator(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);receipt=read(data['receipt'])
    receipt['status']='verified_observation_only';receipt['inputs'].pop('candidate_freeze')
    receipt['inputs']['capture_module']=rec(module.ROOT/'experiments/ball/capture_candidate_flow027.py')
    write(data['receipt'],receipt)
    state=prepare(data)
    assert state['count']==6
    receipt['inputs']['capture_module']=rec(data['models']['primary']);write(data['receipt'],receipt)
    with pytest.raises(ValueError,match='generator'): prepare(data)
