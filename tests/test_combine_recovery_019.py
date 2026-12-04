"""True019 auxiliary comparison preserves accepted measured rows and provenance."""
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.integrated.combine_recovery_019 import combine, combine_frames
from experiments.integrated.evaluate_context_019 import compare_case, digest, freeze_cases


def _table(states):
    return pd.DataFrame([dict(source_frame=n, time_seconds=n/25, state=state,
        x=point[0] if point else None, y=point[1] if point else None, confidence=.7, origin='measured')
        for n, (state, point) in enumerate(states)])


def test_preserves_old_measurements_and_accepts_only_current_observed_candidates():
    baseline = _table([('observed', (10, 10)), ('unknown', None), ('unknown', None)])
    candidate = _table([('observed', (500, 500)), ('observed', (30, 30)), ('predicted', (40, 40))])
    merged, added = combine_frames(baseline, candidate)
    assert added == [1]
    pd.testing.assert_series_equal(merged.iloc[0], baseline.iloc[0], check_exact=True)
    assert merged.iloc[1].x == 30 and merged.iloc[1].y == 30
    assert merged.iloc[2].state == 'unknown' and pd.isna(merged.iloc[2].x)


def _runs(tmp_path):
    source = tmp_path/'source.mp4'
    source.write_bytes(b'fixed source bytes; no decoder/inference involved')
    models = {}
    for name in ('primary', 'old_fusion', 'new019', 'cnn'):
        model = tmp_path/(name+'.pt')
        model.write_bytes(name.encode())
        models[name] = model
    baseline, candidate = tmp_path/'baseline', tmp_path/'candidate'
    baseline.mkdir()
    candidate.mkdir()
    header = 'source_frame,time_seconds,state,x,y,confidence,origin\n'
    baseline.joinpath('ball_tracks.csv').write_text(header+
        '0,0,observed,10.123456789123456789,10,0.812345678901234567,primary_model\n'+
        '1,0.04,unknown,,,,\n2,0.08,unknown,,,,\n')
    candidate.joinpath('ball_tracks.csv').write_text(header+
        '0,0,observed,900,900,0.9,expanded_recovery\n'+
        '1,0.04,observed,30.123456789123456789,40,0.95,scored_ball_recovery_019\n'+
        '2,0.08,predicted,50,60,0.7,prediction_only\n')
    shared = dict(source=str(source), source_sha256=digest(source), source_fps=25,
        source_start_frame=0, processed_frames=3, model=str(models['primary']), model_sha256=digest(models['primary']),
        imgsz=960, search_mode='association_verified', quality_mode='edge')
    old = dict(shared, fusion_model=str(models['old_fusion']), fusion_model_sha256=digest(models['old_fusion']),
        patch_recovery=None, wall_seconds=72.0, processing_fps=10.0, fusion_inference_frames=3)
    new = dict(shared, fusion_model=str(models['new019']), fusion_model_sha256=digest(models['new019']),
        patch_recovery=dict(checkpoint=str(models['cnn']), checkpoint_sha256=digest(models['cnn']), threshold=.9),
        wall_seconds=9999.0, processing_fps=.0003)
    (baseline/'summary.json').write_text(json.dumps(old))
    (candidate/'summary.json').write_text(json.dumps(new))
    expected = {key: old[key] for key in ('model_sha256', 'fusion_model_sha256')}
    labels = tmp_path/'labels.json'
    labels.write_text(json.dumps(dict(source_sha256=digest(source), frames=[
        dict(source_frame=0, visibility='visible', center=[10, 10]),
        dict(source_frame=1, visibility='visible', center=[30, 40]),
        dict(source_frame=2, visibility='uncertain')])))
    return source, baseline, candidate, expected, models


def test_file_overlay_preserves_csv_strings_records_aux_models_and_avoids_runtime_claim(tmp_path):
    _, baseline, candidate, expected, models = _runs(tmp_path)
    original = {p: p.read_bytes() for folder in (baseline, candidate) for p in folder.iterdir()}
    output = tmp_path/'combined'
    result = combine(baseline, candidate, output, required_models=expected)
    with (baseline/'ball_tracks.csv').open(newline='') as stream:
        original_row = next(csv.DictReader(stream))
    with (output/'ball_tracks.csv').open(newline='') as stream:
        written = list(csv.DictReader(stream))
    assert written[0] == original_row  # Preserve all existing measured field strings.
    assert written[1]['x'] == '30.123456789123456789'
    assert written[2]['state'] == 'unknown' and written[2]['x'] == ''
    assert result['model_sha256'] == expected['model_sha256']
    assert result['fusion_model_sha256'] == expected['fusion_model_sha256']
    assert result['auxiliary_added_frames'] == [1]
    assert {r['sha256'] for r in result['auxiliary_models']} == {digest(models['new019']), digest(models['cnn'])}
    assert result['auxiliary_patch_recovery']['threshold'] == .9
    assert 'wall_seconds' not in result and 'processing_fps' not in result
    assert result['timing']['combined_wall_seconds'] is None
    assert result['timing']['status'] == 'unavailable_for_cached_combination'
    assert all(p.read_bytes() == before for p, before in original.items())
    plan = tmp_path/'plan.json'
    freeze_cases(plan, root=tmp_path, definitions={'fixture': ('baseline', 'labels.json', '11', 'fixture')}, required_models=expected)
    report = compare_case(plan, 'fixture', output, mode='additive')
    assert report['passed'] and report['correct_gain'] == 1
    assert len(report['trial']['models']['auxiliary_models']) == 2
    models['new019'].write_bytes(b'replaced checkpoint at same location')
    with pytest.raises(ValueError, match='Auxiliary model hash mismatch'):
        compare_case(plan, 'fixture', output, mode='additive')


def test_distinct_but_self_consistent_source_is_rejected_before_writing(tmp_path):
    _, baseline, candidate, expected, _ = _runs(tmp_path)
    other = tmp_path/'other.mp4'
    other.write_bytes(b'other source')
    summary = json.loads((candidate/'summary.json').read_text())
    summary.update(source=str(other), source_sha256=digest(other))
    (candidate/'summary.json').write_text(json.dumps(summary))
    output = tmp_path/'combined'
    with pytest.raises(ValueError, match='provenance differs: source_sha256'):
        combine(baseline, candidate, output, required_models=expected)
    assert not output.exists()


def test_mutated_candidate_model_is_rejected_before_writing(tmp_path):
    _, baseline, candidate, expected, models = _runs(tmp_path)
    models['new019'].write_bytes(b'mutated')
    output = tmp_path/'combined'
    with pytest.raises(ValueError, match='Model hash mismatch: fusion_model'):
        combine(baseline, candidate, output, required_models=expected)
    assert not output.exists()


def test_prior_output_is_never_overwritten(tmp_path):
    _, baseline, candidate, expected, _ = _runs(tmp_path)
    output = tmp_path/'combined'
    combine(baseline, candidate, output, required_models=expected)
    before = (output/'ball_tracks.csv').read_bytes()
    with pytest.raises(FileExistsError):
        combine(baseline, candidate, output, required_models=expected)
    assert (output/'ball_tracks.csv').read_bytes() == before


def test_legacy_hard_fixture_gets_source_timestamps_without_changing_ball_positions(tmp_path):
    _, baseline, candidate, expected, _ = _runs(tmp_path)
    header, rows = None, None
    with (baseline/'ball_tracks.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        header, rows = list(reader.fieldnames), list(reader)
    header.remove('time_seconds')
    with (baseline/'ball_tracks.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=header, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    summary_file = baseline/'summary.json'
    summary = json.loads(summary_file.read_text())
    summary.update(pixel_identical_source=True, original_frame_offset=420)
    summary_file.write_text(json.dumps(summary))
    output = tmp_path/'combined'
    result = combine(baseline, candidate, output, required_models=expected)
    after = pd.read_csv(output/'ball_tracks.csv')
    assert after.time_seconds.tolist() == [0., .04, .08]
    assert result['source_timestamps_added_for_legacy_csv']
    with (output/'ball_tracks.csv').open(newline='') as stream:
        first = next(csv.DictReader(stream))
    assert all(first[key] == rows[0][key] for key in header)
