"""019 review markers must follow measured output and never invent full timing."""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.integrated import assess_019 as module


def fixture(tmp_path, monkeypatch, *, cached=False, missing_ball_time=False, context=True):
    replay = tmp_path/'trial'
    ball = replay/'ball'
    people = tmp_path/'person_cache'
    baseline = tmp_path/'baseline'
    for directory in (ball, people, baseline):
        directory.mkdir(parents=True)
    source = tmp_path/'source.mp4'
    source.write_bytes(b'fixed source bytes; no inference in these CPU tests')
    model_hashes = {}
    models = {}
    for key in ('model', 'fusion_model'):
        path = tmp_path/(key+'.pt')
        path.write_bytes(key.encode())
        models.update({key: str(path), key+'_sha256': module.base.digest(path)})
        model_hashes[key+'_sha256'] = module.base.digest(path)
    monkeypatch.setattr(module, 'DEFAULT_MODEL_HASHES', model_hashes)
    common = dict(source=str(source), source_sha256=module.base.digest(source), source_start_frame=0,
                  source_fps=25, processed_frames=3)
    summary = dict(common, **models, wall_seconds=2.0)
    if cached:
        summary['cached_comparison_only'] = True
    if missing_ball_time:
        summary.pop('wall_seconds')
    (ball/'summary.json').write_text(json.dumps(summary))
    (baseline/'summary.json').write_text(json.dumps(dict(common, **models)))
    (people/'summary.json').write_text(json.dumps(dict(common, wall_seconds=4.0)))
    people_csv = people/'tracks.csv'
    pd.DataFrame([dict(source_frame=0, time_seconds=0)]).to_csv(people_csv, index=False)
    if context:
        (ball/'control_context.json').write_text(json.dumps(dict(wall_seconds=1.0)))
    def table(points, origins):
        return pd.DataFrame([dict(source_frame=n, time_seconds=n/25, state='observed' if point else 'unknown',
            x=point[0] if point else None, y=point[1] if point else None, origin=origins[n])
            for n, point in enumerate(points)])
    table([(10,10),None,None], ['primary_model',None,None]).to_csv(baseline/'ball_tracks.csv',index=False)
    table([(10,10),(20,20),None], ['primary_model','active_patch_019',None]).to_csv(ball/'ball_tracks.csv',index=False)
    base_report = dict(sequence='SNMOT-191', game_id='11', source_sha256=common['source_sha256'],
                       processed_frames=3, source_fps=25, person=dict(unchanged=True), ball=dict(correct_centers=2),
                       provenance=dict(assessment_module_sha256='historical base module hash'),
                       timing=dict(recorded_serial_person_ball_context_seconds=999))
    calls = []
    def assess_base(actual_replay, sequence, *, expected_frames, players_csv):
        calls.append((actual_replay, sequence, expected_frames, players_csv))
        return copy.deepcopy(base_report)
    monkeypatch.setattr(module.base, 'assess', assess_base)
    return replay, people_csv, baseline, source, calls


def test_verified_baseline_additions_come_from_actual_csv_not_stale_summary(tmp_path, monkeypatch):
    replay, people, baseline, _, calls = fixture(tmp_path, monkeypatch)
    summary_path = replay/'ball/summary.json'
    summary = json.loads(summary_path.read_text())
    summary['patch_added_frames'] = [0,2]  # Deliberately wrong legacy metadata.
    summary_path.write_text(json.dumps(summary))
    report = module.assess(replay, expected_frames=3, players_csv=people, baseline007010=baseline)
    assert calls == [(replay.resolve(),191,3,people)]
    assert report['patch_added_frames'] == [1]
    assert report['addition_review']['method'] == 'current_observed_minus_verified_007010_observed'
    assert report['addition_review']['baseline007010']['tracks_sha256'] == module.base.digest(baseline/'ball_tracks.csv')
    assert report['ball']['correct_centers'] == 2 and report['person'] == {'unchanged':True}
    assert 'fresh' not in report['limits'].lower() and report['evaluation_scope']['repeated_sequence']


@pytest.mark.parametrize('key,value', [('source_sha256','changed'),('source_start_frame',1),('processed_frames',2),('source_fps',50)])
def test_foreign_baseline_source_or_window_rejected(tmp_path, monkeypatch, key, value):
    replay, people, baseline, _, _ = fixture(tmp_path, monkeypatch)
    path = baseline/'summary.json'
    summary = json.loads(path.read_text()); summary[key] = value
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        module.assess(replay, expected_frames=3, players_csv=people, baseline007010=baseline)


def test_baseline_model_bytes_are_verified_not_just_declared_pair(tmp_path, monkeypatch):
    replay, people, baseline, _, _ = fixture(tmp_path, monkeypatch)
    summary = json.loads((baseline/'summary.json').read_text())
    Path(summary['fusion_model']).write_bytes(b'changed checkpoint at same path')
    with pytest.raises(ValueError, match='hash mismatch'):
        module.assess(replay, expected_frames=3, players_csv=people, baseline007010=baseline)


@pytest.mark.parametrize('cached,missing_ball_time,context', [(True,False,True),(False,True,True),(False,False,False)])
def test_cached_or_missing_stage_times_never_become_combined_fps(tmp_path, monkeypatch, cached, missing_ball_time, context):
    replay, people, baseline, _, _ = fixture(tmp_path, monkeypatch, cached=cached, missing_ball_time=missing_ball_time, context=context)
    report = module.assess(replay, expected_frames=3, players_csv=people, baseline007010=baseline)
    timing = report['timing']
    assert timing['recorded_serial_person_ball_context_seconds'] is None
    assert timing['serial_stage_fps_excluding_bundle_encoding'] is None
    assert timing['recorded_stage_seconds']['person'] == 4.0
    if missing_ball_time:
        assert timing['recorded_stage_seconds']['ball'] is None
    assert timing['status'] != 'recorded_serial_stages_only'


def test_all_measured_stage_times_remain_explicitly_narrow(tmp_path, monkeypatch):
    replay, people, _, _, _ = fixture(tmp_path, monkeypatch)
    report = module.assess(replay, expected_frames=3, players_csv=people)
    assert report['timing']['recorded_serial_person_ball_context_seconds'] == 7.0
    assert report['timing']['serial_stage_fps_excluding_bundle_encoding'] == 3/7
    assert report['timing']['status'] == 'recorded_serial_stages_only'
    assert 'not full-system latency' in report['timing']['limits']
    assert report['patch_added_frames'] == [1]
    assert report['addition_review']['method'] == 'actual_classifier_origin_only'
    assert report['addition_review']['baseline007010'] is None


@pytest.mark.parametrize('value', [None,True,-1,float('nan'),float('inf')])
def test_invalid_explicit_stage_time_fails_before_historical_base(tmp_path, monkeypatch, value):
    replay, people, _, _, calls = fixture(tmp_path, monkeypatch)
    path = replay/'ball/summary.json'; summary = json.loads(path.read_text()); summary['wall_seconds'] = value
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='duration'):
        module.assess(replay, expected_frames=3, players_csv=people)
    assert calls == []


def test_other_known_game_sequence_does_not_inherit_sequence191_freshness_wording(tmp_path, monkeypatch):
    replay, people, _, _, _ = fixture(tmp_path, monkeypatch)
    report = module.assess(replay, sequence=196, expected_frames=3, players_csv=people)
    assert not report['evaluation_scope']['repeated_sequence']
    assert 'sequence 191' not in report['limits'].lower()
    assert 'fresh' not in report['limits'].lower()
    assert 'known-game' in report['ball']['limits']

def test_auxiliary_checkpoint_is_verified_before_scoring_and_bound_to_report(tmp_path,monkeypatch):
    replay,people,baseline,_,calls=fixture(tmp_path,monkeypatch)
    checkpoint=tmp_path/'additional019.pt';checkpoint.write_bytes(b'fixed completed additional weights')
    summary_path=replay/'ball/summary.json';summary=json.loads(summary_path.read_text())
    summary['auxiliary_models']=[dict(model=str(checkpoint),sha256=module.base.digest(checkpoint),role='additional_ball_recovery_019')]
    summary_path.write_text(json.dumps(summary))
    report=module.assess(replay,expected_frames=3,players_csv=people,baseline007010=baseline)
    assert report['provenance']['models']['auxiliary_models']==[dict(path=str(checkpoint.resolve()),sha256=module.base.digest(checkpoint),role='additional_ball_recovery_019')]
    assert report['provenance']['assessment_019_inputs_sha256'][str(checkpoint.resolve())]==module.base.digest(checkpoint)
    assert len(calls)==1
    checkpoint.write_bytes(b'replaced model bytes at the same filename')
    with pytest.raises(ValueError,match='Auxiliary model hash mismatch'):
        module.assess(replay,expected_frames=3,players_csv=people,baseline007010=baseline)
    assert len(calls)==1  # Rejection occurs before historical scoring.


def test_auxiliary_checkpoint_cannot_change_during_assessment(tmp_path,monkeypatch):
    replay,people,_,_,calls=fixture(tmp_path,monkeypatch)
    checkpoint=tmp_path/'additional019.pt';checkpoint.write_bytes(b'fixed completed additional weights')
    summary_path=replay/'ball/summary.json';summary=json.loads(summary_path.read_text())
    summary['auxiliary_models']=[dict(model=str(checkpoint),sha256=module.base.digest(checkpoint),role='additional_ball_recovery_019')]
    summary_path.write_text(json.dumps(summary));original=module.base.assess
    def mutate(*args,**kwargs):
        result=original(*args,**kwargs);checkpoint.write_bytes(b'changed during scoring');return result
    monkeypatch.setattr(module.base,'assess',mutate)
    with pytest.raises(ValueError,match='input changed'):
        module.assess(replay,expected_frames=3,players_csv=people)
    assert len(calls)==1
