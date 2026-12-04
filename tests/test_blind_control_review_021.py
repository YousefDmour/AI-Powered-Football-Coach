"""Source-bound blind review packaging must not expose model suggestions."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from experiments.possession.build_blind_review_021 import build,validate_plan


def source_plan(tmp_path):
    video=tmp_path/'raw.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,64))
    assert writer.isOpened()
    for n in range(8):writer.write(np.full((64,64,3),(20+n,120,20),np.uint8))
    writer.release();sha=hashlib.sha256(video.read_bytes()).hexdigest()
    plan=dict(schema='control_review_plan021',sources=[dict(id='clip',video=str(video),source_sha256=sha,start_frame=0,count=8,fps=10,team_labels=dict(team_a='dark',team_b='white'),predicted_owner='PRIVATE_OWNER')],samples=[dict(id='one',source_id='clip',source_frame=1,stratum='uniform',predicted_owner='PRIVATE_OWNER'),dict(id='two',source_id='clip',source_frame=7)],selection_policy='uniform')
    filename=tmp_path/'plan.json';filename.write_text(json.dumps(plan));return filename,plan


def test_blind_public_bundle_excludes_private_prediction_extras_and_keeps_original_pixels(tmp_path):
    plan_file,_=source_plan(tmp_path);out=tmp_path/'public';manifest=build(plan_file,out)
    assert manifest['has_model_reveal'] is False and not (out/'model_reveal.json').exists()
    for filename in out.glob('*.json'):
        text=filename.read_text(encoding='utf-8');assert 'PRIVATE_OWNER' not in text and 'predicted_owner' not in text
    row=manifest['samples'][0];image=cv2.imread(str(out/row['image']))
    cap=cv2.VideoCapture(str(tmp_path/'raw.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,1);ok,original=cap.read();cap.release()
    assert ok and np.array_equal(image,original) and image.shape[:2]==(row['height'],row['width'])
    assert [c['source_frame'] for c in row['context']]==[0,6]
    cap=cv2.VideoCapture(str(out/manifest['sources'][0]['video']));assert cap.get(cv2.CAP_PROP_FRAME_COUNT)==8 and cap.get(cv2.CAP_PROP_FPS)==10;cap.release()


def test_bad_source_hash_rejects_before_publishing(tmp_path):
    path,plan=source_plan(tmp_path);plan['sources'][0]['source_sha256']='0'*64;path.write_text(json.dumps(plan));out=tmp_path/'public'
    with pytest.raises(ValueError,match='hash mismatch'):build(path,out)
    assert not out.exists()


def test_existing_review_and_user_labels_are_never_overwritten(tmp_path):
    plan_file,_=source_plan(tmp_path);out=tmp_path/'public';out.mkdir();labels=out/'user_review.json';labels.write_bytes(b'original human review')
    with pytest.raises(FileExistsError):build(plan_file,out)
    assert labels.read_bytes()==b'original human review'


def test_duplicate_or_outside_source_samples_cannot_be_packaged(tmp_path):
    _,plan=source_plan(tmp_path);plan['samples'][1]['source_frame']=1
    with pytest.raises(ValueError,match='Duplicate sampled'):validate_plan(plan,tmp_path)
    plan['samples'][1]['source_frame']=8
    with pytest.raises(ValueError,match='outside source'):validate_plan(plan,tmp_path)
