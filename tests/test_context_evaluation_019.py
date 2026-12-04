"""Acceptance gates must expose frame swaps and reject stale source-bound trials."""
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.integrated.evaluate_context_019 import compare_case, compare_frames, digest, freeze_cases


def tracks(points):
    return pd.DataFrame([dict(source_frame=n, time_seconds=n/25,
        state='observed' if p is not None else 'unknown', x=p[0] if p else None, y=p[1] if p else None)
        for n, p in enumerate(points)])


def visible(count):
    return [dict(source_frame=n, visibility='visible', center=[10, 10]) for n in range(count)]


def test_additive_rejects_equal_total_frame_swap_replacement_discloses_it():
    before, after = tracks([(10, 10), None]), tracks([None, (10, 10)])
    replacement = compare_frames(before, after, visible(2), mode='replacement')
    additive = compare_frames(before, after, visible(2), mode='additive')
    assert replacement['correct_gain'] == 0 and replacement['passed']
    assert replacement['gained_correct_frames'] == [1]
    assert replacement['lost_baseline_correct_frames'] == [0]
    assert not additive['gates']['additive_preserves_baseline_correct']
    assert not additive['passed']


def test_wrong_transitions_cannot_be_hidden_in_correct_recall_gain():
    before = tracks([None, (200, 200), (200, 200), None])
    after = tracks([(200, 200), (10, 10), (300, 300), (10, 10)])
    report = compare_frames(before, after, visible(4))
    assert report['new_wrong_frames'] == [0]
    assert report['fixed_wrong_frames'] == [1]
    assert report['changed_wrong_center_frames'] == [2]
    assert report['gained_correct_frames'] == [1, 3]
    assert report['scores']['trial']['wrong_centers_on_visible_frames'] == 2
    assert report['passed_scored_gates']  # Equal wrong counts; transition lists remain explicit.


def test_true_absence_wrong_center_and_boundary_are_distinct():
    before, after = tracks([None]*3), tracks([(30, 10), (31, 10), (10, 10)])
    labels = visible(2) + [dict(source_frame=2, visibility='not_visible')]
    report = compare_frames(before, after, labels)
    assert report['scores']['trial']['correct_centers'] == 1  # Inclusive20px boundary.
    assert report['new_wrong_frames'] == [1]
    assert report['new_absence_false_frames'] == [2]
    assert not report['passed_scored_gates']


def test_uncertain_and_missing_references_never_become_absence_negatives():
    labels = [dict(source_frame=0, visibility='uncertain')]
    report = compare_frames(tracks([None, None]), tracks([(10, 10), (10, 10)]), labels)
    assert report['uncertain_frames_excluded'] == 1
    assert report['unannotated_frames_excluded'] == 1
    assert report['reviewed_absence_frames'] == 0
    assert report['scores']['trial']['false_visible_on_not_visible_frames'] == 0
    assert report['scores']['trial']['visible_frame_recall'] is None
    assert report['unscored_addition_frames'] == [0, 1]
    assert report['passed_scored_gates'] and report['pending_visual_review'] and not report['passed']


def test_unscored_removal_also_requires_review_but_unchanged_empty_labels_are_safe():
    before = tracks([(10, 10)])
    assert compare_frames(before, before.copy(), [])['passed']
    report = compare_frames(before, tracks([None]), [])
    assert report['unscored_output_change_frames'] == [0]
    assert report['unscored_addition_frames'] == []
    assert not report['passed']


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), 'oops'])
def test_invalid_measured_coordinates_rejected(bad):
    after = tracks([(bad, 10)])
    with pytest.raises(ValueError, match='coordinates must be finite'):
        compare_frames(tracks([None]), after, visible(1))


def test_duplicate_out_of_window_or_bad_visibility_references_rejected():
    before = tracks([None])
    for labels in [visible(1)*2, [dict(source_frame=1, visibility='uncertain')],
                   [dict(source_frame=0, visibility='absent')]]:
        with pytest.raises(ValueError):
            compare_frames(before, before, labels)
    with pytest.raises(ValueError, match='consecutive'):
        compare_frames(pd.concat([before, before], ignore_index=True), before, [])


def bound_runs(tmp_path):
    source = tmp_path/'source.mp4'
    source.write_bytes(b'immutable test source, no inference')
    models = {}
    for name in ('model', 'fusion_model'):
        model = tmp_path/(name+'.pt')
        model.write_bytes(name.encode())
        models[name] = str(model)
        models[name+'_sha256'] = digest(model)
    summary = dict(source=str(source), source_sha256=digest(source), source_start_frame=0,
        processed_frames=2, source_fps=25, imgsz=960, search_mode='association_verified',
        quality_mode='edge', **models)
    folders = []
    for name in ('baseline', 'trial'):
        folder = tmp_path/name
        folder.mkdir()
        tracks([(10, 10), None]).to_csv(folder/'ball_tracks.csv', index=False)
        (folder/'summary.json').write_text(json.dumps(summary))
        folders.append(folder)
    labels = tmp_path/'labels.json'
    labels.write_text(json.dumps(dict(source_sha256=digest(source), frames=visible(2))))
    plan = tmp_path/'plan.json'
    freeze_cases(plan, root=tmp_path, definitions={'fixture': ('baseline', 'labels.json', '11', 'test fixture')},
        required_models={k: v for k, v in summary.items() if k in ('model_sha256', 'fusion_model_sha256')})
    return plan, source, folders[0], folders[1], labels


def test_source_bound_comparison_allows_verified_fusion_replacement_and_records_hash(tmp_path):
    plan, _, _, trial, _ = bound_runs(tmp_path)
    summary = json.loads((trial/'summary.json').read_text())
    candidate = tmp_path/'candidate019.pt'
    candidate.write_bytes(b'new independently hashed detector')
    summary.update(fusion_model=str(candidate), fusion_model_sha256=digest(candidate))
    (trial/'summary.json').write_text(json.dumps(summary))
    report = compare_case(plan, 'fixture', trial)
    assert report['passed']
    assert report['trial']['models']['fusion_model']['sha256'] == digest(candidate)
    assert report['baseline']['models']['fusion_model']['sha256'] != digest(candidate)


@pytest.mark.parametrize('target', ['source', 'baseline_csv', 'labels', 'model'])
def test_freeze_rejects_changed_bytes_even_with_same_paths(tmp_path, target):
    plan, source, baseline, trial, labels = bound_runs(tmp_path)
    changed = {'source': source, 'baseline_csv': baseline/'ball_tracks.csv', 'labels': labels,
               'model': tmp_path/'model.pt'}[target]
    changed.write_bytes(changed.read_bytes()+b' ')
    with pytest.raises(ValueError, match='hash mismatch'):
        compare_case(plan, 'fixture', trial)


@pytest.mark.parametrize('field,value', [('source_start_frame', 1), ('processed_frames', 1), ('source_fps', 50)])
def test_trial_timeline_metadata_mismatch_is_rejected(tmp_path, field, value):
    plan, _, _, trial, _ = bound_runs(tmp_path)
    summary = json.loads((trial/'summary.json').read_text())
    summary[field] = value
    (trial/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        compare_case(plan, 'fixture', trial)


def test_exclusive_reports_and_frozen_configuration_guard(tmp_path):
    plan, _, _, trial, _ = bound_runs(tmp_path)
    output = tmp_path/'report.json'
    compare_case(plan, 'fixture', trial, output=output)
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        compare_case(plan, 'fixture', trial, output=output)
    assert output.read_bytes() == original
    config = tmp_path/'config.json'
    config.write_text('{"threshold":0.9}')
    data = json.loads(plan.read_text())
    data['trial_configuration'] = dict(path=str(config), sha256=digest(config))
    plan.write_text(json.dumps(data))
    config.write_text('{"threshold":0.5}')
    with pytest.raises(ValueError, match='configuration changed'):
        compare_case(plan, 'fixture', trial)


def test_primary_replacement_is_not_silently_scored_as_fusion019(tmp_path):
    plan, _, _, trial, _ = bound_runs(tmp_path)
    candidate = tmp_path/'other_primary.pt'
    candidate.write_bytes(b'wrong primary for this experiment')
    summary_file = trial/'summary.json'
    summary = json.loads(summary_file.read_text())
    summary.update(model=str(candidate), model_sha256=digest(candidate))
    summary_file.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='primary model differs'):
        compare_case(plan, 'fixture', trial)


def test_current_trials_cannot_omit_timestamps_using_legacy_baseline_exception(tmp_path):
    plan, _, _, trial, _ = bound_runs(tmp_path)
    table = pd.read_csv(trial/'ball_tracks.csv').drop(columns='time_seconds')
    table.to_csv(trial/'ball_tracks.csv', index=False)
    with pytest.raises(ValueError, match='requires time_seconds'):
        compare_case(plan, 'fixture', trial)
