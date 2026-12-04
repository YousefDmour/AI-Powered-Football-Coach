"""Blinded control scoring never treats predictions or missing labels as truth."""
import copy
from datetime import datetime,timedelta
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision.video_dashboard import load_timeline
from vision.evaluate_control_review import (digest,evaluate,freeze_predictions,pending_status,
    score_annotations,read_json)


def _write(path,value):path.write_text(json.dumps(value),encoding='utf-8')


def prepared(tmp_path):
    source=tmp_path/'source.avi';writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'FFV1'),25,(96,80))
    assert writer.isOpened()
    for n in range(6):writer.write(np.full((80,96,3),(0,100+n,0),np.uint8))
    writer.release()
    people_dir=tmp_path/'players';ball_dir=tmp_path/'ball';people_dir.mkdir();ball_dir.mkdir()
    people=people_dir/'tracks.csv';balls=ball_dir/'ball_tracks.csv';timeline=tmp_path/'timeline.json'
    people.write_text('source_frame,time_seconds,track_id,team,x1,y1,x2,y2\n'+''.join(
        f'{n},{n/25},a,team_a,10,10,30,60\n{n},{n/25},b,team_b,50,10,70,60\n' for n in range(6)))
    balls.write_text('source_frame,time_seconds,state,x,y\n'+''.join(
        f'{n},{n/25},unknown,,\n' if n==3 else f'{n},{n/25},observed,20,60\n' for n in range(6)))
    person_model=tmp_path/'person.pt';ball_model=tmp_path/'ball.pt';person_model.write_bytes(b'person fixture');ball_model.write_bytes(b'ball fixture')
    shared=dict(source=str(source),source_sha256=digest(source),source_start_frame=0,processed_frames=6,source_fps=25.)
    _write(people_dir/'summary.json',dict(shared,stride=1,model=str(person_model),model_sha256=digest(person_model)))
    _write(ball_dir/'summary.json',dict(shared,cached_players_csv=str(people),model=str(ball_model),model_sha256=digest(ball_model)))
    _write(timeline,load_timeline(people,balls))
    manifest=tmp_path/'manifest.json';spec=dict(id='clip',source_sha256=digest(source),source_fps=25.,start_frame=0,count=6,width=96,height=80,video='media/clip.webm')
    _write(manifest,dict(schema='blind_control_review021',version=1,sources=[spec],samples=[dict(id=f's{n}',source_id='clip',source_frame=n,time_seconds=n/25) for n in range(6)],selection_policy='uniform fixed before predictions'))
    predictions=tmp_path/'predictions.json';frozen=freeze_predictions(manifest,{'clip':dict(players_csv=people,ball_csv=balls,timeline=timeline)},predictions)
    return dict(source=source,people=people,balls=balls,timeline=timeline,manifest=manifest,predictions=predictions,frozen=frozen,person_model=person_model,ball_model=ball_model)


def seal(review):
    payload={key:review[key] for key in ('schema','review_manifest_sha256','sources','review_phase','locked_at','reveal_exposed_at','annotations','team_labels','team_mapping_verified','reviewer')}
    text=json.dumps(payload,ensure_ascii=False,separators=(',',':'))
    review.update(locked_review_json=text,locked_review_sha256=hashlib.sha256(text.encode()).hexdigest())
    return review


def labeled(data):
    freeze=datetime.fromisoformat(data['frozen']['created_at']);reviewed=(freeze+timedelta(seconds=1)).isoformat();locked=(freeze+timedelta(seconds=2)).isoformat()
    categories=['unclear','keeper_hands','none','visible_control','visible_control','visible_control'];labels=[]
    for n,category in enumerate(categories):
        labels.append(dict(sample_id=f's{n}',source_id='clip',source_frame=n,category=category,
            team='team_b' if n==4 else 'team_a' if category=='visible_control' else 'unknown',
            owner_point=[60,40] if n==4 else [20,40] if category in ('visible_control','keeper_hands') else None,
            no_controller=n==2,notes='',reviewed_at=reviewed,blinded_at_label=True))
    return seal(dict(schema='visible_control_review021',review_manifest_sha256=digest(data['manifest']),sources=[dict(id='clip',source_sha256=digest(data['source']))],reviewer=dict(id='reviewer',type='human',independent=True,blinded=True),review_phase='blind_locked',locked_at=locked,reveal_exposed_at=None,annotations=labels,team_labels={'clip':dict(team_a='dark',team_b='white')},team_mapping_verified={'clip':True}))


def score(data,tmp_path,review=None):
    review_file=tmp_path/'review.json';_write(review_file,review or labeled(data))
    return evaluate(data['manifest'],review_file,data['predictions'])


def test_freeze_and_pending_status_have_no_fabricated_accuracy(tmp_path):
    data=prepared(tmp_path);result=pending_status(data['manifest'],data['predictions'])
    assert result['status']=='pending_independent_human_review' and result['selected_samples']==6
    assert result['metrics_available'] is False and result['sample_metrics'] is None and result['reviewed_samples']==0
    assert {r['role'] for r in data['frozen']['sources'][0]['models']}=={'person','ball'}


def test_correct_wrong_abstain_and_false_assignment_denominators_are_separate(tmp_path):
    result=score(prepared(tmp_path),tmp_path);metrics=result['sample_metrics']
    assert result['evidence_classification']=='independent_blinded_human_review_sample'
    assert metrics['owner']['correct']==metrics['owner']['wrong']==metrics['owner']['abstained']==1
    assert metrics['owner']['conditional_precision']==.5
    assert metrics['owner']['decisive_coverage']==pytest.approx(2/3)
    assert metrics['owner']['correct_recall_on_scorable_visible_control']==pytest.approx(1/3)
    assert metrics['team']['correct']==metrics['team']['wrong']==metrics['team']['abstained']==1
    assert metrics['no_controller']['false_assignments']==1 and metrics['no_controller']['confirmed_samples']==1
    assert metrics['counts']['keeper_hands_unsupported']==metrics['counts']['unclear_excluded']==1
    assert result['global_match_accuracy_established'] is False and result['temporally_independent_samples_assumed'] is False


def test_no_controller_requires_explicit_confirmation(tmp_path):
    data=prepared(tmp_path);review=labeled(data);review['annotations'][2]['no_controller']=False;seal(review)
    metrics=score(data,tmp_path,review)['sample_metrics']
    assert metrics['no_controller']['confirmed_samples']==0 and metrics['no_controller']['false_assignment_rate'] is None
    assert metrics['counts']['no_controller_unconfirmed_excluded']==1


def test_team_mapping_unverified_does_not_create_team_accuracy(tmp_path):
    data=prepared(tmp_path);review=labeled(data);review['team_mapping_verified']['clip']=False;seal(review)
    metrics=score(data,tmp_path,review)['sample_metrics']
    assert metrics['team']['scorable_samples']==0 and metrics['team']['conditional_precision'] is None
    assert metrics['owner']['correct']==1


def test_assistant_labels_remain_development_evidence_even_if_independent_flag_true(tmp_path):
    data=prepared(tmp_path);review=labeled(data);review['reviewer']['type']='assistant';seal(review)
    assert score(data,tmp_path,review)['evidence_classification']=='assistant_or_nonindependent_development_review_only'

@pytest.mark.parametrize('change,match',[
    (lambda r:r.update(review_phase='draft'),'Draft'),
    (lambda r:r['annotations'].pop(),'Incomplete'),
    (lambda r:r['annotations'][5].update(owner_point=[True,40]),'numeric'),
    (lambda r:r['annotations'][5].update(owner_point=[96,40]),'outside'),
    (lambda r:r['annotations'][5].update(source_frame=4),'source/frame'),
    (lambda r:r['annotations'][5].update(no_controller=True),'Controller'),
])
def test_invalid_or_incomplete_labels_are_rejected(tmp_path,change,match):
    data=prepared(tmp_path);review=labeled(data);change(review);seal(review)
    with pytest.raises(ValueError,match=match):score(data,tmp_path,review)


def test_locked_payload_prevents_post_reveal_label_and_mapping_changes(tmp_path):
    data=prepared(tmp_path);review=labeled(data);review['annotations'][5]['team']='team_b'
    with pytest.raises(ValueError,match='changed after'):score(data,tmp_path,review)
    review=labeled(data);review['team_mapping_verified']['clip']=False
    with pytest.raises(ValueError,match='changed after'):score(data,tmp_path,review)


def test_reveal_is_allowed_only_after_the_blind_lock(tmp_path):
    data=prepared(tmp_path);review=labeled(data);review['review_phase']='revealed';review['reveal_exposed_at']=(datetime.fromisoformat(review['locked_at'])+timedelta(seconds=1)).isoformat()
    assert score(data,tmp_path,review)['predictions_revealed_after_lock'] is True
    review['reveal_exposed_at']=(datetime.fromisoformat(review['locked_at'])-timedelta(seconds=1)).isoformat()
    with pytest.raises(ValueError,match='before label lock'):score(data,tmp_path,review)

@pytest.mark.parametrize('key',['source','timeline','person_model'])
def test_replaced_frozen_inputs_are_rejected_even_at_same_path(tmp_path,key):
    data=prepared(tmp_path);data[key].write_bytes(b'replaced bytes')
    with pytest.raises(ValueError,match='hash mismatch'):pending_status(data['manifest'],data['predictions'])


def test_forged_timeline_assignment_without_current_ball_cannot_be_frozen(tmp_path):
    data=prepared(tmp_path);timeline=read_json(data['timeline']);timeline['frames'][3]['possession'].update(team='team_a',track_id='a');_write(data['timeline'],timeline)
    with pytest.raises(ValueError,match='current measured ball'):freeze_predictions(data['manifest'],{'clip':dict(players_csv=data['people'],ball_csv=data['balls'],timeline=data['timeline'])},tmp_path/'new_binding.json')


def test_ambiguous_overlapping_boxes_cannot_earn_owner_credit():
    label=dict(source_id='clip',source_frame=0,category='visible_control',team='team_a',owner_point=[20,40],no_controller=False)
    people=[dict(track_id=key,x1=10,y1=10,x2=30,y2=60) for key in ('a','other')]
    runtime={'clip':dict(frames={0:dict(possession=dict(team='team_a',track_id='a'))},players={0:people})}
    metrics=score_annotations({'s':label},runtime,{'clip':True})['sample_metrics']
    assert metrics['owner']['scorable_samples']==0 and metrics['owner']['conditional_precision'] is None
    assert metrics['counts']['owner_geometry_ambiguous']==1 and metrics['team']['correct']==1


def test_visible_controller_not_detected_is_reported_as_a_detector_miss():
    label=dict(source_id='clip',source_frame=0,category='visible_control',team='team_a',owner_point=[50,40],no_controller=False)
    runtime={'clip':dict(frames={0:dict(possession=dict(team='team_a',track_id='a'))},players={0:[dict(track_id='a',x1=10,y1=10,x2=30,y2=60)]})}
    metrics=score_annotations({'s':label},runtime,{'clip':True})['sample_metrics']
    assert metrics['counts']['controller_detector_miss']==1 and metrics['owner']['wrong']==1


def test_existing_evaluation_report_is_never_overwritten(tmp_path):
    data=prepared(tmp_path);review_file=tmp_path/'review.json';_write(review_file,labeled(data));out=tmp_path/'report.json'
    evaluate(data['manifest'],review_file,data['predictions'],out);before=out.read_bytes()
    with pytest.raises(FileExistsError):evaluate(data['manifest'],review_file,data['predictions'],out)
    assert out.read_bytes()==before

def test_actual_browser_point_objects_and_keeper_without_point_are_supported(tmp_path):
    data=prepared(tmp_path);review=labeled(data)
    review['annotations'][1]['owner_point']=None
    for annotation in review['annotations']:
        if annotation['owner_point'] is not None:
            x,y=annotation['owner_point'];annotation['owner_point']=dict(x=x,y=y)
    seal(review)
    result=score(data,tmp_path,review)
    assert result['sample_metrics']['owner']['correct']==1
    assert result['sample_metrics']['counts']['keeper_hands_unsupported']==1


def test_browser_owner_point_object_rejects_noncoordinate_fields(tmp_path):
    data=prepared(tmp_path);review=labeled(data);review['annotations'][5]['owner_point']=dict(x=20,y=40,track_id='a');seal(review)
    with pytest.raises(ValueError,match='x and y only'):score(data,tmp_path,review)

def test_public_review_asset_hash_is_checked_before_scoring(tmp_path):
    from vision.evaluate_control_review import manifest_data
    data=prepared(tmp_path);manifest=read_json(data['manifest']);asset=tmp_path/'original.png';asset.write_bytes(b'original review image')
    manifest['samples'][0].update(image='original.png',image_sha256=digest(asset),width=96,height=80);_write(data['manifest'],manifest)
    manifest_data(data['manifest']);asset.write_bytes(b'changed public image')
    with pytest.raises(ValueError,match='asset hash mismatch'):manifest_data(data['manifest'])


def test_public_review_asset_cannot_escape_the_review_folder(tmp_path):
    from vision.evaluate_control_review import manifest_data
    data=prepared(tmp_path);manifest=read_json(data['manifest']);manifest['samples'][0].update(image='../outside.png',image_sha256='0'*64);_write(data['manifest'],manifest)
    with pytest.raises(ValueError,match='escapes public'):manifest_data(data['manifest'])


def test_review_sample_pixel_geometry_must_match_original_source(tmp_path):
    from vision.evaluate_control_review import manifest_data
    data=prepared(tmp_path);manifest=read_json(data['manifest']);manifest['samples'][0]['width']=48;_write(data['manifest'],manifest)
    with pytest.raises(ValueError,match='geometry differs'):manifest_data(data['manifest'])

@pytest.mark.parametrize('field,value',[
    ('schema','different_review_schema'),
    ('review_manifest_sha256','0'*64),
    ('sources',[dict(id='clip',source_sha256='0'*64)]),
    ('locked_at','2099-01-01T00:00:00+00:00'),
])
def test_committed_scope_cannot_differ_from_current_review(tmp_path,field,value):
    data=prepared(tmp_path);review=labeled(data);committed=json.loads(review['locked_review_json']);committed[field]=value
    text=json.dumps(committed,separators=(',',':'));review['locked_review_json']=text;review['locked_review_sha256']=hashlib.sha256(text.encode()).hexdigest()
    with pytest.raises(ValueError,match='scope changed after blind lock'):score(data,tmp_path,review)


def test_outer_lock_time_cannot_be_rewritten_after_answers_are_committed(tmp_path):
    data=prepared(tmp_path);review=labeled(data);review['locked_at']=(datetime.fromisoformat(review['locked_at'])+timedelta(seconds=5)).isoformat()
    with pytest.raises(ValueError,match='scope changed after blind lock'):score(data,tmp_path,review)

@pytest.mark.parametrize('field,value',[('review_phase','draft'),('review_phase','revealed'),('reveal_exposed_at','2099-01-01T00:00:00Z')])
def test_commitment_must_record_a_blind_unrevealed_lock(tmp_path,field,value):
    data=prepared(tmp_path);review=labeled(data);committed=json.loads(review['locked_review_json']);committed[field]=value
    text=json.dumps(committed,separators=(',',':'));review['locked_review_json']=text;review['locked_review_sha256']=hashlib.sha256(text.encode()).hexdigest()
    with pytest.raises(ValueError,match='not blind when locked'):score(data,tmp_path,review)


def test_actual_full_ui_lock_payload_and_later_reveal_remain_valid(tmp_path):
    data=prepared(tmp_path);review=labeled(data);committed=json.loads(review['locked_review_json'])
    committed['locked_review_json']=None;committed['locked_review_sha256']=None
    text=json.dumps(committed,separators=(',',':'));review['locked_review_json']=text;review['locked_review_sha256']=hashlib.sha256(text.encode()).hexdigest()
    review['review_phase']='revealed';review['reveal_exposed_at']=(datetime.fromisoformat(review['locked_at'])+timedelta(seconds=1)).isoformat()
    assert score(data,tmp_path,review)['predictions_revealed_after_lock'] is True
