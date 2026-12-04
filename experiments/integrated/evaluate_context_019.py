"""CPU-only, source-bound comparison of frozen019 trials and known baselines.

No inference, training, thresholds, or existing results are modified here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'context_019_evaluation_v1'
DEFAULT_MODEL_HASHES = {
    'model_sha256': 'c923fb0fa6a21afdc60c878af34302d7eecba17c1c85d5fe437b26d3b7e5e47a',
    'fusion_model_sha256': '9d93ca3c4491eb252f1deed8d28ee23c98d1ada08f7c9b0f0e601aca51208f60',
}
# Paths, source groups, and prior exposure are fixed independently of019 results.
CASE_DEFINITIONS = {
    '191': ('outputs/vision/integrated_016/baseline/ball', 'outputs/vision/provider_validation_191/labels.json', '11', 'development/regression;016/018 already evaluated'),
    '192': ('outputs/vision/patch_018/reserved192/baseline/ball', 'outputs/vision/provider_validation_192/labels.json', '11', 'regression;018 already evaluated'),
    '187': ('outputs/vision/player_tracking_015/provider/integrated_ball', 'outputs/vision/provider_validation_187/labels.json', '11', 'known development regression'),
    '149': ('outputs/vision/player_tracking_015/reserved/integrated_ball', 'outputs/vision/provider_validation_149/labels.json', '8', 'known development regression'),
    '116': ('outputs/vision/player_tracking_015/fresh/integrated_ball', 'outputs/vision/provider_validation_116/labels.json', '7', 'known development regression'),
    'local325': ('outputs/vision/player_tracking_015/local/integrated_fast_ball', 'outputs/vision/patch_018/regression/local325_labels.json', 'local', 'no independent ball accuracy labels'),
    'local600': ('outputs/vision/accuracy_013/local_minute', 'outputs/vision/patch_018/regression/local600_labels.json', 'local', '31 sparse positives; legacy full-quality baseline'),
    'hard200': ('outputs/vision/patch_018/hard/200/ball_baseline', 'outputs/vision/patch_018/hard/200/labels.json', '11', 'known hard regression; lossless stage of original420..544'),
    'absence75': ('outputs/vision/accuracy_013/absence_75', 'outputs/vision/validation_absence/labels_75.json', 'local', '5 reviewed absence frames/25; legacy full-quality baseline'),
    'absence94': ('outputs/vision/accuracy_013/absence_94', 'outputs/vision/validation_absence/labels_94.json', 'local', '5 reviewed absence frames/25; legacy full-quality baseline'),
    'absence224': ('outputs/vision/accuracy_013/absence_224', 'outputs/vision/validation_absence/labels_224.json', 'local', '5 reviewed absence frames/25; legacy full-quality baseline'),
}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be an integer')
    try:
        number = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f'{name} must be an integer') from error
    if not math.isfinite(number) or number != int(number):
        raise ValueError(f'{name} must be an integer')
    return int(number)


def validate_table(table, *, start=None, count=None, fps=None):
    required = {'source_frame', 'state', 'x', 'y'}
    if not required.issubset(table.columns) or len(table) == 0:
        raise ValueError('Nonempty ball table requires source_frame,state,x,y')
    numbers = [integer(n, 'source_frame') for n in table.source_frame]
    if min(numbers) < 0 or numbers != list(range(numbers[0], numbers[0]+len(numbers))):
        raise ValueError('Ball timeline must be consecutive, ordered, and unique')
    if start is not None and numbers != list(range(start, start+count)):
        raise ValueError('Ball timeline differs from recorded frame range')
    for row in table.to_dict('records'):
        if not isinstance(row['state'], str) or not row['state']:
            raise ValueError('Ball state must be a nonempty string')
        if row['state'] == 'observed':
            try:
                finite = all(math.isfinite(float(row[k])) for k in ('x', 'y'))
            except (TypeError, ValueError):
                finite = False
            if not finite:
                raise ValueError('Observed ball coordinates must be finite')
    if fps is not None:
        if 'time_seconds' not in table:
            raise ValueError('Source-bound ball table requires time_seconds')
        for frame, stamp in zip(numbers, table.time_seconds):
            if not math.isfinite(float(stamp)) or not math.isclose(float(stamp), frame/fps, abs_tol=1e-6, rel_tol=0):
                raise ValueError('Ball timestamps differ from source frames/FPS')
    return numbers


def reference_map(annotations, numbers):
    result = {}
    for row in annotations:
        number = integer(row['source_frame'], 'annotation source_frame')
        if number in result or number not in numbers:
            raise ValueError('Duplicate or out-of-window annotation')
        visibility = row['visibility']
        if visibility not in ('visible', 'not_visible', 'uncertain'):
            raise ValueError('Unknown annotation visibility')
        if visibility == 'visible':
            center = row.get('center')
            if not isinstance(center, (list, tuple)) or len(center) != 2 or not all(math.isfinite(float(v)) for v in center):
                raise ValueError('Visible reference requires a finite2D center')
        result[number] = row
    return result


def _changed(before, after):
    a, b = before['state'] == 'observed', after['state'] == 'observed'
    if a != b:
        return True
    return a and math.dist((float(before['x']), float(before['y'])), (float(after['x']), float(after['y']))) > 1e-9


def compare_frames(baseline, trial, annotations, *, mode='replacement', tolerance=20):
    """Compare current measurements; references never supply output positions.

    Replacement can trade individual correct frames if all per-case count gates
    pass. Additive recovery additionally cannot lose any baseline-correct frame.
    Uncertain or unannotated outputs are excluded from accuracy and changed
    measurements there remain explicitly pending review.
    """
    if mode not in ('replacement', 'additive'):
        raise ValueError('Mode must be replacement or additive')
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Center tolerance must be positive and finite')
    annotations = list(annotations)
    numbers = validate_table(baseline)
    if validate_table(trial) != numbers:
        raise ValueError('Baseline/trial frame ranges differ')
    labels = reference_map(annotations, set(numbers))
    counts = {'baseline': Counter(), 'trial': Counter()}
    lists = {key: [] for key in ('gained_correct_frames', 'lost_baseline_correct_frames',
        'new_wrong_frames', 'fixed_wrong_frames', 'changed_wrong_center_frames',
        'new_absence_false_frames', 'fixed_absence_false_frames', 'unscored_output_change_frames',
        'unscored_addition_frames', 'changed_baseline_observed_frames')}
    details = []
    for before, after in zip(baseline.to_dict('records'), trial.to_dict('records')):
        number = integer(before['source_frame'], 'source_frame')
        label = labels.get(number)
        visibility = label['visibility'] if label else 'unannotated'
        scored = visibility in ('visible', 'not_visible')
        changed = _changed(before, after)
        statuses, errors = {}, {}
        for name, row in [('baseline', before), ('trial', after)]:
            observed = row['state'] == 'observed'
            error = math.dist((float(row['x']), float(row['y'])), tuple(float(v) for v in label['center'])) if observed and visibility == 'visible' else None
            status = ('correct' if error <= tolerance else 'wrong') if error is not None else 'missed' if visibility == 'visible' else ('false_visible' if observed else 'absent') if visibility == 'not_visible' else 'excluded'
            counts[name][status] += 1
            statuses[name], errors[name] = status, error
        a, b = statuses['baseline'], statuses['trial']
        for condition, key in [
            (a != 'correct' and b == 'correct', 'gained_correct_frames'),
            (a == 'correct' and b != 'correct', 'lost_baseline_correct_frames'),
            (a != 'wrong' and b == 'wrong', 'new_wrong_frames'),
            (a == 'wrong' and b != 'wrong', 'fixed_wrong_frames'),
            (a == b == 'wrong' and changed, 'changed_wrong_center_frames'),
            (a != 'false_visible' and b == 'false_visible', 'new_absence_false_frames'),
            (a == 'false_visible' and b != 'false_visible', 'fixed_absence_false_frames'),
            (not scored and changed, 'unscored_output_change_frames'),
            (not scored and before['state'] != 'observed' and after['state'] == 'observed', 'unscored_addition_frames'),
            (before['state'] == 'observed' and changed, 'changed_baseline_observed_frames'),
        ]:
            if condition:
                lists[key].append(number)
        details.append(dict(source_frame=number, visibility=visibility, baseline=a, trial=b,
            baseline_error_pixels=errors['baseline'], trial_error_pixels=errors['trial']))
    a, b = counts['baseline'], counts['trial']
    gates = dict(correct_count_nonregression=b['correct'] >= a['correct'],
        wrong_visible_count_nonregression=b['wrong'] <= a['wrong'],
        reviewed_absence_false_count_nonregression=b['false_visible'] <= a['false_visible'],
        additive_preserves_baseline_correct=mode != 'additive' or not lists['lost_baseline_correct_frames'])
    visible = sum(row['visibility'] == 'visible' for row in annotations)
    summary = {name: dict(correct_centers=counter['correct'], wrong_centers_on_visible_frames=counter['wrong'],
        missed_visible_frames=counter['missed'], false_visible_on_not_visible_frames=counter['false_visible'],
        visible_frame_recall=counter['correct']/visible if visible else None) for name, counter in counts.items()}
    return dict(mode=mode, center_tolerance_pixels=tolerance, processed_frames=len(numbers),
        visible_annotated_frames=visible, reviewed_absence_frames=sum(r['visibility'] == 'not_visible' for r in annotations),
        uncertain_frames_excluded=sum(r['visibility'] == 'uncertain' for r in annotations),
        unannotated_frames_excluded=len(numbers)-len(labels), scores=summary, correct_gain=b['correct']-a['correct'],
        **lists, gates=gates, passed_scored_gates=all(gates.values()),
        pending_visual_review=bool(lists['unscored_output_change_frames']),
        passed=all(gates.values()) and not lists['unscored_output_change_frames'],
        baseline_observed_outputs_unchanged=not lists['changed_baseline_observed_frames'], details=details,
        limits='Counts score current measured centers only. Missing/uncertain labels are not absence. Sparse or empty labels cannot establish global accuracy. Known-game regressions are not untouched final evaluation.')


def _model_files(summary):
    result = {}
    for field, hash_field in [('model', 'model_sha256'), ('fusion_model', 'fusion_model_sha256')]:
        path, expected = summary.get(field), summary.get(hash_field)
        if path is None and expected is None:
            continue
        if not path or not expected or digest(path) != expected:
            raise ValueError(f'Model hash mismatch: {field}')
        result[field] = dict(path=str(Path(path).resolve()), sha256=expected)
    patch = summary.get('patch_recovery')
    if patch:
        if digest(patch['checkpoint']) != patch['checkpoint_sha256']:
            raise ValueError('Patch checkpoint hash mismatch')
        result['patch_checkpoint'] = dict(path=str(Path(patch['checkpoint']).resolve()), sha256=patch['checkpoint_sha256'])
        if patch.get('configuration'):
            result['patch_configuration'] = dict(path=str(Path(patch['configuration']).resolve()), sha256=digest(patch['configuration']))
    auxiliaries = summary.get('auxiliary_models')
    if auxiliaries is not None:
        if not isinstance(auxiliaries, list):
            raise ValueError('Auxiliary models must be an explicit list')
        verified = []
        for entry in auxiliaries:
            if (not isinstance(entry, dict) or not isinstance(entry.get('role'), str)
                    or not entry['role'] or not entry.get('model') or not entry.get('sha256')):
                raise ValueError('Auxiliary model requires model,sha256,role')
            if digest(entry['model']) != entry['sha256']:
                raise ValueError('Auxiliary model hash mismatch')
            verified.append(dict(path=str(Path(entry['model']).resolve()), sha256=entry['sha256'], role=entry['role']))
        result['auxiliary_models'] = verified
    return result


def _load_run(folder, *, allow_missing_timestamps=False):
    folder = Path(folder).resolve()
    summary_file, tracks_file = folder/'summary.json', folder/'ball_tracks.csv'
    summary = read_json(summary_file)
    source = Path(summary['source']).resolve()
    if digest(source) != summary['source_sha256']:
        raise ValueError('Source hash mismatch')
    start = integer(summary['source_start_frame'], 'source_start_frame')
    count = integer(summary['processed_frames'], 'processed_frames')
    fps = float(summary['source_fps'])
    if start < 0 or count < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid recorded source frame range/FPS')
    table = pd.read_csv(tracks_file)
    if 'time_seconds' not in table and allow_missing_timestamps:
        if not summary.get('pixel_identical_source') or summary.get('original_frame_offset') != 420:
            raise ValueError('Only the verified historical hard200 stage may omit timestamps')
        validate_table(table, start=start, count=count)
    else:
        validate_table(table, start=start, count=count, fps=fps)
    metadata = dict(source=str(source), source_sha256=summary['source_sha256'],
        source_start_frame=start, processed_frames=count, source_fps=fps,
        summary=str(summary_file), summary_sha256=digest(summary_file), tracks=str(tracks_file), tracks_sha256=digest(tracks_file),
        legacy_timestamp_absence_allowed=allow_missing_timestamps,
        timestamp_validation='per-frame seconds/FPS' if 'time_seconds' in table else 'historical hard200 source-frame indices; original CSV has no timestamps',
        models=_model_files(summary), settings={k: summary.get(k) for k in ('imgsz', 'search_mode', 'quality_mode', 'quality_recovery', 'fusion_policy', 'recover_closeups', 'patch_recovery')})
    return table, summary, metadata


def freeze_cases(output, *, names=None, root=ROOT, definitions=CASE_DEFINITIONS, required_models=DEFAULT_MODEL_HASHES, trial_config=None):
    chosen = list(definitions) if names is None else list(names)
    if len(set(chosen)) != len(chosen) or not chosen or any(n not in definitions for n in chosen):
        raise ValueError('Choose distinct known evaluation cases')
    result = dict(schema=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(),
        baseline_model_hashes=dict(required_models), cases={},
        policy='Per-case correct/wrong/reviewed-absence nonregression; additive additionally loses zero baseline-correct frames. Changed unscored measurements require review.',
        limits='Game9 is reused validation. Games7/8/11 are excluded from detector training but already used in development. This plan freezes regression artifacts, not a new unseen-game benchmark.')
    for name in chosen:
        baseline, labels, game, exposure = definitions[name]
        table, summary, metadata = _load_run(Path(root)/baseline, allow_missing_timestamps=name == 'hard200')
        if any(summary.get(k) != v for k, v in required_models.items()):
            raise ValueError(f'{name}: baseline is not frozen007+010')
        label_path = (Path(root)/labels).resolve()
        annotations = read_json(label_path)
        if annotations.get('source_sha256') != metadata['source_sha256']:
            raise ValueError(f'{name}: reference source hash differs')
        reference_map(annotations['frames'], set(table.source_frame))
        result['cases'][name] = dict(metadata, labels=str(label_path), labels_sha256=digest(label_path), source_game=game, prior_exposure=exposure)
    if trial_config is not None:
        result['trial_configuration'] = dict(path=str(Path(trial_config).resolve()), sha256=digest(trial_config))
    write_new(output, result)
    return result


def compare_case(plan_file, name, trial_dir, *, mode='replacement', output=None):
    plan = read_json(plan_file)
    if plan.get('schema') != SCHEMA:
        raise ValueError('Unknown evaluation plan schema')
    case = plan['cases'][name]
    for path_key, hash_key in [('source', 'source_sha256'), ('summary', 'summary_sha256'), ('tracks', 'tracks_sha256'), ('labels', 'labels_sha256')]:
        if digest(case[path_key]) != case[hash_key]:
            raise ValueError(f'Frozen {path_key} hash mismatch')
    if 'trial_configuration' in plan:
        config = plan['trial_configuration']
        if digest(config['path']) != config['sha256']:
            raise ValueError('Frozen trial configuration changed')
    before, _, baseline_meta = _load_run(Path(case['tracks']).parent, allow_missing_timestamps=case.get('legacy_timestamp_absence_allowed', False))
    for key in ('source_sha256', 'source_start_frame', 'processed_frames', 'source_fps', 'models', 'settings'):
        if baseline_meta[key] != case[key]:
            raise ValueError(f'Frozen baseline metadata differs: {key}')
    trial, _, trial_meta = _load_run(trial_dir)
    if trial_meta['models'].get('model', {}).get('sha256') != case['models']['model']['sha256']:
        raise ValueError('Trial primary model differs from frozen007 baseline')
    for key in ('source_sha256', 'source_start_frame', 'processed_frames', 'source_fps'):
        if trial_meta[key] != case[key]:
            raise ValueError(f'Trial provenance differs: {key}')
    annotations = read_json(case['labels'])
    if annotations.get('source_sha256') != case['source_sha256']:
        raise ValueError('Reference source hash differs')
    report = compare_frames(before, trial, annotations['frames'], mode=mode)
    report.update(case=name, source_game=case['source_game'], prior_exposure=case['prior_exposure'],
        plan_sha256=digest(plan_file), evaluation_code_sha256=digest(__file__), baseline=case, trial=trial_meta, production_enabled=False)
    if output is not None:
        write_new(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freeze = commands.add_parser('freeze', help='Snapshot known baseline/source/reference artifacts')
    freeze.add_argument('--output', type=Path, required=True)
    freeze.add_argument('--cases', nargs='+', choices=CASE_DEFINITIONS)
    freeze.add_argument('--trial-config', type=Path)
    compare = commands.add_parser('compare', help='Score a completed source-bound trial without inference')
    compare.add_argument('--plan', type=Path, required=True)
    compare.add_argument('--case', required=True, help='Case name frozen in the supplied plan')
    compare.add_argument('--trial', type=Path, required=True, help='Directory with ball_tracks.csv and summary.json')
    compare.add_argument('--mode', choices=['replacement', 'additive'], required=True)
    compare.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'freeze':
        result = freeze_cases(args.output, names=args.cases, trial_config=args.trial_config)
        print(json.dumps(dict(frozen_cases=list(result['cases']), output=str(args.output))))
    else:
        report = compare_case(args.plan, args.case, args.trial, mode=args.mode, output=args.output)
        print(json.dumps({k: report[k] for k in ('case', 'mode', 'correct_gain', 'lost_baseline_correct_frames', 'new_wrong_frames', 'passed_scored_gates', 'pending_visual_review', 'passed')}))


if __name__ == '__main__':
    main()
