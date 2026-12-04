"""Frozen019 CNN deployment uses007+010 current proposals, never GT positions."""
import copy
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.integrated.active_patch_019 import (
    POLICY, apply, freeze_protocol, load_point, load_protocol, release, verify_raw,
)
from experiments.integrated.evaluate_context_019 import digest


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _fixture(tmp_path):
    source=tmp_path/'source.mp4';source.write_bytes(b'fixed source; no model or video inference in tests')
    weights=[]
    for name in ('007','010'):
        path=tmp_path/(name+'.pt');path.write_bytes(name.encode());weights.append(path)
    required=dict(model_sha256=digest(weights[0]),fusion_model_sha256=digest(weights[1]))
    baseline=tmp_path/'baseline';baseline.mkdir()
    (baseline/'ball_tracks.csv').write_text('source_frame,time_seconds,state,x,y,confidence,origin,model_disagreement,candidate_count\n'+
        '0,0,observed,900.123456789123456789,900,0.71234567890123456,primary_model,False,2\n'+
        ''.join(f'{n},{n/25},unknown,,,,,False,0\n' for n in range(1,6)))
    _write(baseline/'summary.json',dict(source=str(source),source_sha256=digest(source),source_start_frame=0,
        processed_frames=6,source_fps=25,model=str(weights[0]),fusion_model=str(weights[1]),**required,wall_seconds=5.,processing_fps=1.2))
    person=tmp_path/'people.csv';person.write_text('source_frame,x1,y1,x2,y2\n')
    records=[]
    for n in range(6):
        proposal=dict(bbox=[100.,100.,110.,110.],confidence=.8,imgsz=960)
        records.append(dict(source_frame=n,first=[copy.deepcopy(proposal)] if n!=3 else [],
            second=[copy.deepcopy(proposal)] if n!=3 else [],people=[],cut=False))
    raw=tmp_path/'raw.json'
    _write(raw,dict(source=str(source),source_sha256=digest(source),source_fps=25,source_start_frame=0,processed_frames=6,
        baseline_tracks=str(baseline/'ball_tracks.csv'),baseline_tracks_sha256=digest(baseline/'ball_tracks.csv'),
        people_sha256={str(person):digest(person)},model_sha256=list(required.values()),scales=[960,1280],confidence_floor=.05,
        prefilter='Current raw measured box passes small_white_ball and fails valid_ball. No reference labels or coordinates used.',records=records))
    source_manifest=tmp_path/'source_manifest.json';_write(source_manifest,{'frames':[]})
    training=tmp_path/'training';training.mkdir()
    points={}
    for variant in ('strict','one_percent'):
        checkpoint=training/('best.pt' if variant=='strict' else 'best_one_percent.pt')
        checkpoint.write_bytes(('fake checkpoint '+variant).encode())
        selected=dict(qualified=True,threshold=.95 if variant=='strict' else .9,negative_count=200,
            nongreen_true_positive=30,true_positive=35,false_positive=0 if variant=='strict' else 2)
        points[variant]=dict(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),selected=selected)
    _write(training/'operating_points.json',dict(source_manifest_sha256=digest(source_manifest),dataset_sha256='d'*64,
        patch_manifest_sha256='e'*64,points=points,frozen_before_external_tests=True))
    _write(training/'result.json',dict(operating_points_sha256=digest(training/'operating_points.json'),
        source_manifest_sha256=digest(source_manifest),dataset_sha256='d'*64))
    selection=tmp_path/'ablation_selection.json'
    _write(selection,dict(schema='context_patch_ablation_selection_019',source_manifest_sha256=digest(source_manifest),
        frozen_before_external_tests=True,points={variant:dict(selected_training_root=str(training),
            checkpoint=points[variant]['checkpoint'],checkpoint_sha256=points[variant]['checkpoint_sha256'],
            threshold=points[variant]['selected']['threshold'],qualified=True,
            operating_points_sha256=digest(training/'operating_points.json')) for variant in points}))
    protocol=tmp_path/'active_protocol.json'
    freeze_protocol(protocol,root=tmp_path,cases={'fixture':'raw.json'},expected_models=required,
        allowed_training=[training],selection=selection,source_manifest=source_manifest)
    point=load_point(training,'strict',load_protocol(protocol))
    binding=tmp_path/'selection_binding.json';_write(binding,point)
    cache=json.loads(raw.read_text())
    for record in cache['records']:
        for candidate in record['first']+record['second']:candidate['appearance_score']=.99
    cache.update(raw_cache=str(raw),raw_cache_sha256=digest(raw),patch_checkpoint=point['checkpoint'],
        patch_checkpoint_sha256=point['checkpoint_sha256'],appearance_threshold=point['threshold'],variant='strict',patches_scored=10,
        selection_binding=str(binding),selection_binding_sha256=digest(binding),active_protocol=str(protocol),
        active_protocol_sha256=digest(protocol),policy=POLICY)
    scored=tmp_path/'scored.json';_write(scored,cache)
    return dict(source=source,baseline=baseline,raw=raw,training=training,selection=selection,protocol=protocol,
        scored=scored,person=person,required=required)


def test_causal_current_measurements_preserve_old_observed_rows_and_reset_on_missing_pair(tmp_path):
    f=_fixture(tmp_path);output=tmp_path/'trial'
    result=apply(f['scored'],output)
    before=pd.read_csv(f['baseline']/'ball_tracks.csv');after=pd.read_csv(output/'ball_tracks.csv')
    assert result['active_patch_provenance']['added_frames']==[2]
    assert after.state.tolist()==['observed','unknown','observed','unknown','unknown','unknown']
    assert after.iloc[2].x==105 and after.iloc[2].y==105 and after.iloc[2].origin=='active_patch_019'
    pd.testing.assert_series_equal(before.iloc[0],after.iloc[0],check_exact=True)
    with (f['baseline']/'ball_tracks.csv').open(newline='') as stream:original=next(csv.DictReader(stream))
    with (output/'ball_tracks.csv').open(newline='') as stream:written=next(csv.DictReader(stream))
    assert written==original
    assert result['model_sha256']==f['required']['model_sha256']
    assert result['fusion_model_sha256']==f['required']['fusion_model_sha256']
    assert 'wall_seconds' not in result and result['timing']['combined_wall_seconds'] is None


def test_score_threshold_cannot_be_retuned_at_apply_time(tmp_path):
    f=_fixture(tmp_path);data=json.loads(f['scored'].read_text());data['appearance_threshold']=.5;_write(f['scored'],data)
    with pytest.raises(ValueError,match='checkpoint or threshold changed'):apply(f['scored'],tmp_path/'trial')


def test_scoring_cannot_change_original_candidate_geometry(tmp_path):
    f=_fixture(tmp_path);data=json.loads(f['scored'].read_text());data['records'][2]['first'][0]['bbox'][0]=99.;_write(f['scored'],data)
    with pytest.raises(ValueError,match='changed measured candidates'):apply(f['scored'],tmp_path/'trial')


def test_score_binding_cannot_redirect_the_original_baseline(tmp_path):
    f=_fixture(tmp_path);data=json.loads(f['scored'].read_text());data['baseline_tracks']=str(tmp_path/'other.csv');_write(f['scored'],data)
    with pytest.raises(ValueError,match='Scored input provenance differs'):apply(f['scored'],tmp_path/'trial')


def test_changed_people_and_nonconsecutive_raw_frames_are_rejected(tmp_path):
    f=_fixture(tmp_path);f['person'].write_text('changed people')
    with pytest.raises(ValueError,match='people cache hash mismatch'):verify_raw(f['raw'],expected_models=f['required'])
    # A separate fresh fixture tests chronology without masking by changed people.
    nested=tmp_path/'second';nested.mkdir();g=_fixture(nested)
    cache=json.loads(g['raw'].read_text());cache['records'][2]['source_frame']=3;_write(g['raw'],cache)
    with pytest.raises(ValueError,match='consecutive baseline timeline'):verify_raw(g['raw'],expected_models=g['required'])


def test_only_frozen_selected_dataset_and_qualified_operating_points_are_allowed(tmp_path):
    f=_fixture(tmp_path);protocol=load_protocol(f['protocol'])
    with pytest.raises(ValueError,match='Unapproved CNN training root'):load_point(tmp_path/'other','strict',protocol)
    data=json.loads(f['selection'].read_text());data['points']['strict']['threshold']=.5;_write(f['selection'],data)
    with pytest.raises(ValueError,match='differs from validation'):load_point(f['training'],'strict',protocol)


def test_runtime_release_uses_existing_adapter_schema_and_active_ball_pair(tmp_path):
    f=_fixture(tmp_path);output=tmp_path/'release.json'
    result=release(f['training'],'strict',output,protocol_file=f['protocol'])
    assert result['schema']=='ball_patch_recovery_018'
    assert result['primary_sha256']==f['required']['model_sha256']
    assert result['fusion_sha256']==f['required']['fusion_model_sha256']
    assert result['appearance_threshold']==.95 and result['production_enabled'] is False
    with pytest.raises(FileExistsError):release(f['training'],'strict',output,protocol_file=f['protocol'])
