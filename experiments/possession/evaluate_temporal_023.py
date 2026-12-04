"""Compare a causal control candidate with frozen baseline inputs and locked labels.

This harness replays cached measurements only. It neither runs a neural network
nor creates labels, and writes every experiment into a new output directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import re
import time

from vision.control_context import load_context
from vision.evaluate_control_review import (
    TEAMS, _check, _frozen, _locked, _record, _runtime, digest, manifest_data,
    read_json, score_annotations, when, write_new,
)
from vision.possession import Possession
from vision.video_dashboard import load_timeline


ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / 'outputs/vision/control_temporal_023'
OLD = ROOT / 'outputs/vision/control_validation_021'
DEFAULT_CONTROL_POLICY = 'vision.continuity_control:ConfirmedOwnerPossession'


# Fixed before holdout scoring. These gates describe the locked sample only;
# no observed holdout result or command-line parameter selects the criteria.
ACCEPTANCE_PROTOCOLS = {
    'development': dict(id='locked_sample_gain_without_regression023_v1',
                        correct_owner_count='strict_increase',
                        maximum_new_wrong_owners=0, maximum_new_wrong_teams=0,
                        maximum_lost_correct_owners=0, maximum_lost_correct_teams=0,
                        maximum_new_false_assignments=0, maximum_false_assignment_count_increase=0),
    'holdout': dict(id='locked_sample_noninferiority023_v1',
                    correct_owner_count='not_decreased',
                    maximum_new_wrong_owners=0, maximum_new_wrong_teams=0,
                    maximum_lost_correct_owners=0, maximum_lost_correct_teams=0,
                    maximum_new_false_assignments=0, maximum_false_assignment_count_increase=0),
}


def policy_class(reference):
    """Import an explicitly selected class, without modifying production globals."""
    module_name, separator, name = reference.partition(':')
    if not separator:
        module_name, separator, name = reference.rpartition('.')
    if not module_name or not separator or not name:
        raise ValueError('Control policy must be module:Class or module.Class')
    selected = getattr(importlib.import_module(module_name), name)
    if not inspect.isclass(selected):
        raise ValueError('Control policy must identify a class')
    return selected


def _code_record(selected):
    filename = inspect.getsourcefile(selected)
    if filename is None:
        raise ValueError('Control policy needs an inspectable source file')
    return dict(class_name=f'{selected.__module__}:{selected.__qualname__}',
                **_record(filename))


def _profile(instance, parameters):
    profile = getattr(instance, 'profile', None)
    if callable(profile):
        result = profile()
    else:
        result = {key: getattr(instance, key) for key in ('required', 'window')
                  if hasattr(instance, key)}
    # Reject opaque or nonfinite settings instead of silently losing provenance.
    json.dumps(result, allow_nan=False)
    return dict(constructor_parameters=deepcopy(parameters), resolved_profile=result)


def _runs(manifest_file, runs_file):
    document = read_json(runs_file)
    if document.get('schema') == 'visible_control_predictions021':
        manifest, sources, samples, binding, runtimes = _frozen(manifest_file, runs_file)
        return manifest, sources, samples, binding['created_at'], runtimes, True
    # A new holdout may supply a source mapping after its caches are frozen.
    # Its actual freeze time is mandatory; file timestamps are not substitutes.
    manifest, sources, samples = manifest_data(manifest_file)
    created_at = document.get('created_at')
    when(created_at, 'run prediction freeze time')
    run_sources = document.get('sources')
    if not isinstance(run_sources, dict) or set(run_sources) != set(sources):
        raise ValueError('Runs require a created_at timestamp and exact source mapping')
    runtimes = {sid: _runtime(spec, run_sources[sid]) for sid, spec in sources.items()}
    return manifest, sources, samples, created_at, runtimes, False


def _current_prediction(estimate, team, counts, people, ball, totals):
    if not isinstance(estimate, dict) or estimate.get('team') != team or team not in (*TEAMS, 'unknown'):
        raise ValueError('Policy return value and last control team disagree')
    totals[team] += 1
    if counts != dict(totals):
        raise ValueError('Policy cumulative counts disagree with current emitted decisions')
    owner = estimate.get('track_id')
    if team in TEAMS:
        matches = [row for row in people if row['track_id'] == owner and row['team'] == team]
        if ball is None or not owner or len(matches) != 1:
            raise ValueError('Assigned control lacks a current measured ball/player/team')
    elif owner is not None:
        raise ValueError('Unresolved control cannot assert an owner')


def replay_policy(baseline, runtime, selected, parameters=None):
    """Replay the same measured rows, source window, scene cuts and context vetoes."""
    parameters = {} if parameters is None else deepcopy(parameters)
    instance = selected(baseline['fps'], **parameters)
    profile = _profile(instance, parameters)
    paths = runtime['files']
    metadata = read_json(paths['ball_summary'])
    player_metadata = read_json(paths['players_summary'])
    context = load_context(Path(paths['ball_csv']).with_name('control_context.json'),
                           Path(paths['players_csv']), Path(paths['ball_csv']), metadata)
    cuts = set(metadata.get('scene_cuts', [])) | set(player_metadata.get('scene_cuts', []))
    timeline = deepcopy(baseline)
    totals = dict.fromkeys((*TEAMS, 'unknown'), 0)
    started = time.perf_counter()
    for frame in timeline['frames']:
        n = frame['source_frame']
        people = [dict(row) for row in runtime['players'].get(n, [])]
        for row in people:
            if row['track_id'] in context.get(n, {}):
                row['control_context'] = 'contested'
        team, counts = instance.update(deepcopy(frame['ball']), people, cut=n in cuts)
        estimate = deepcopy(instance.last)
        _current_prediction(estimate, team, counts, people, frame['ball'], totals)
        estimate['frames'] = dict(totals)
        known = totals['team_a'] + totals['team_b']
        estimate['control_coverage'] = known / sum(totals.values())
        estimate['share_of_confirmed'] = {key: totals[key] / known if known else None for key in TEAMS}
        frame['possession'] = estimate
    wall_seconds = time.perf_counter() - started
    # Preserve the dashboard frame schema while making the experimental policy explicit.
    timeline['control_policy'] = dict(class_name=f'{selected.__module__}:{selected.__qualname__}',
                                      **profile, current_measurement_only=True)
    settings = profile['resolved_profile']
    settings_text = json.dumps(settings, sort_keys=True, separators=(',', ':'), allow_nan=False)
    standard = selected is Possession
    timeline['control_profile'] = dict(
        name='standard' if standard else 'temporal',
        id='causal_visible_foot_control' if standard else 'temporal_motion_023', parameters=settings,
        parameters_sha256=hashlib.sha256(settings_text.encode('utf-8')).hexdigest(),
        policy_code_sha256=_code_record(selected)['sha256'],
        baseline_code_sha256=_code_record(Possession)['sha256'],
    )
    return timeline, dict(policy_replay_wall_seconds=wall_seconds,
                          replay_fps=len(timeline['frames']) / wall_seconds if wall_seconds else None,
                          **profile)


def _runtime_for_timeline(runtime, timeline):
    return dict(runtime, frames={frame['source_frame']: frame for frame in timeline['frames']})


def _transition_summary(before, after):
    first = {row['sample_id']: row for row in before['details']}
    last = {row['sample_id']: row for row in after['details']}
    if set(first) != set(last):
        raise ValueError('Before and after scored different samples')
    result = {}
    for target in ('owner', 'team'):
        field = target + '_result'
        result[target] = dict(
            gained_correct=[key for key in first if first[key][field] != 'correct' and last[key][field] == 'correct'],
            lost_previously_correct=[key for key in first if first[key][field] == 'correct' and last[key][field] != 'correct'],
            new_wrong=[key for key in first if first[key][field] != 'wrong' and last[key][field] == 'wrong'],
            transitions=dict(Counter(f'{first[key][field]}->{last[key][field]}' for key in first)),
        )
    result['no_controller'] = dict(
        new_false_assignments=[key for key in first if first[key]['no_controller_result'] != 'false_assignment'
                               and last[key]['no_controller_result'] == 'false_assignment'],
        removed_false_assignments=[key for key in first if first[key]['no_controller_result'] == 'false_assignment'
                                   and last[key]['no_controller_result'] != 'false_assignment'],
    )
    return result


def _nonregression_checks(before, after, transitions):
    return dict(
        no_new_wrong_owners=not transitions['owner']['new_wrong'],
        no_new_wrong_teams=not transitions['team']['new_wrong'],
        no_lost_correct_owners=not transitions['owner']['lost_previously_correct'],
        no_lost_correct_teams=not transitions['team']['lost_previously_correct'],
        no_new_false_assignments=not transitions['no_controller']['new_false_assignments'],
        false_assignment_count_not_increased=(after['sample_metrics']['no_controller']['false_assignments']
                                             <= before['sample_metrics']['no_controller']['false_assignments']),
    )


def acceptance(before, after, transitions):
    """Development requires actual extra correct owners and no sample regression."""
    checks = dict(
        more_correct_owners=after['sample_metrics']['owner']['correct'] > before['sample_metrics']['owner']['correct'],
        **_nonregression_checks(before, after, transitions),
    )
    return dict(passed=all(checks.values()), checks=checks,
                scope='This locked reviewed sample only; requires separate holdout review before acceptance.')


def holdout_acceptance(before, after, transitions):
    """Apply the predefined zero-regression holdout gate; equal results can pass."""
    checks = dict(
        correct_owner_count_not_decreased=(after['sample_metrics']['owner']['correct']
                                           >= before['sample_metrics']['owner']['correct']),
        **_nonregression_checks(before, after, transitions),
    )
    return dict(passed=all(checks.values()), checks=checks,
                scope='Noninferiority on this locked holdout sample only; no population accuracy claim.')


def _timeline_summary(timeline):
    frames = timeline['frames']
    totals = frames[-1]['possession']['frames']
    return dict(processed_frames=len(frames), source_start_frame=frames[0]['source_frame'],
                current_measured_ball_frames=sum(row['ball'] is not None for row in frames),
                current_assigned_frames=totals['team_a'] + totals['team_b'], control_frames=totals,
                control_coverage=frames[-1]['possession']['control_coverage'],
                reason_counts=dict(Counter(row['possession'].get('reason') for row in frames)))


def _control_brief(frame):
    estimate = frame['possession']
    return {key: estimate.get(key) for key in ('team', 'track_id', 'reason', 'candidate_track_id',
                                               'confirmation_frames')}


def _intervals(rows, fps):
    groups = []
    for row in rows:
        if not groups or row['source_frame'] != groups[-1][-1]['source_frame'] + 1:
            groups.append([])
        groups[-1].append(row)
    result = []
    for group in groups:
        first, last = group[0]['source_frame'], group[-1]['source_frame']
        representatives = sorted({0, len(group) // 2, len(group) - 1})
        result.append(dict(start_frame=first, end_frame_inclusive=last, count=len(group),
                           start_seconds=first / fps, end_seconds_exclusive=(last + 1) / fps,
                           representative_ids=[group[index] for index in representatives]))
    return result


def change_audit(timelines, samples, before, after):
    """Expose every changed frame; sample accuracy never labels whole episodes."""
    sampled = {(row['source_id'], row['source_frame']): key for key, row in samples.items()}
    first = {row['sample_id']: row for row in before['details']}
    last = {row['sample_id']: row for row in after['details']}
    sources = {}
    for sid, (baseline, candidate) in timelines.items():
        rows = []
        for original, proposed in zip(baseline['frames'], candidate['frames']):
            old, new = _control_brief(original), _control_brief(proposed)
            if old == new:
                continue
            n = original['source_frame']; key = sampled.get((sid, n))
            added = old['team'] not in TEAMS and new['team'] in TEAMS
            record = dict(source_frame=n, baseline=old, candidate=new,
                          emitted_owner_changed=(old['team'], old['track_id']) != (new['team'], new['track_id']),
                          added_assignment=added,
                          lost_assignment=old['team'] in TEAMS and new['team'] not in TEAMS,
                          scoring_status='locked_sample_only' if key else 'unscored_outside_locked_sample',
                          sample_id=key)
            if key:
                record['locked_sample_before'] = first[key]
                record['locked_sample_after'] = last[key]
            rows.append(record)
        additions = [row for row in rows if row['added_assignment']]
        sources[sid] = dict(
            processed_frames=len(baseline['frames']), changed_frames=len(rows),
            emitted_owner_changed_frames=sum(row['emitted_owner_changed'] for row in rows),
            added_assignment_frames=len(additions),
            added_assignment_frames_outside_locked_sample=sum(row['sample_id'] is None for row in additions),
            changed_intervals=_intervals(rows, baseline['fps']),
            added_assignment_intervals=_intervals(additions, baseline['fps']),
            frames=rows,
        )
    return dict(schema='temporal_control_full_run_change_audit023', sources=sources,
                accuracy_inferred_for_unreviewed_frames=False,
                limits='Every added assignment outside the locked sample is unscored. '
                       'Contiguous changed episodes are not independently reviewed accuracy evidence.')


def evaluate(manifest_file, review_file, runs_file, output, *,
             control_policy=DEFAULT_CONTROL_POLICY,
             policy_parameters=None, profile='temporal023', role='development'):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new experiment destination; earlier artifacts are preserved')
    if role not in ('development', 'holdout'):
        raise ValueError('Evaluation role must be development or holdout')
    protocol = deepcopy(ACCEPTANCE_PROTOCOLS[role])
    acceptance_evaluator = acceptance if role == 'development' else holdout_acceptance
    parameters = {} if policy_parameters is None else policy_parameters
    if not isinstance(parameters, dict):
        raise ValueError('Policy parameters must be a JSON object')
    json.dumps(parameters, allow_nan=False)
    manifest_file, review_file, runs_file = (Path(p).resolve() for p in (manifest_file, review_file, runs_file))
    input_records = [_record(path) for path in (manifest_file, review_file, runs_file)]
    selected = policy_class(control_policy)
    code = dict(candidate=_code_record(selected), baseline=_code_record(Possession),
                harness=_record(__file__), scoring=_record(inspect.getsourcefile(score_annotations)),
                dashboard_reconstruction=_record(inspect.getsourcefile(load_timeline)),
                control_context=_record(inspect.getsourcefile(load_context)))
    manifest, sources, samples, frozen_at, runtimes, frozen_binding = _runs(manifest_file, runs_file)
    review = read_json(review_file)
    labels = _locked(review, sources, samples, digest(manifest_file), frozen_at)
    timelines = {}; baseline_runtimes = {}; candidate_runtimes = {}; provenance = []
    for sid, runtime in runtimes.items():
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', sid):
            raise ValueError('Source id is unsafe as an output directory')
        paths = runtime['files']
        baseline = load_timeline(Path(paths['players_csv']), Path(paths['ball_csv']))
        frozen_frames = [runtime['frames'][n] for n in sorted(runtime['frames'])]
        if baseline['frames'] != frozen_frames:
            raise ValueError('Frozen baseline differs from current load_timeline reconstruction')
        replayed, baseline_timing = replay_policy(baseline, runtime, Possession)
        if replayed['frames'] != baseline['frames']:
            raise ValueError('Baseline replay differs from validated dashboard reconstruction')
        candidate, candidate_timing = replay_policy(baseline, runtime, selected, parameters)
        baseline_runtimes[sid] = _runtime_for_timeline(runtime, replayed)
        candidate_runtimes[sid] = _runtime_for_timeline(runtime, candidate)
        timelines[sid] = (replayed, candidate)
        provenance.append(dict(id=sid, source_sha256=sources[sid]['source_sha256'],
                               files={key: _record(path) for key, path in paths.items()}, models=runtime['models'],
                               baseline=dict(_timeline_summary(replayed), **baseline_timing),
                               candidate=dict(_timeline_summary(candidate), **candidate_timing)))
    before = score_annotations(labels, baseline_runtimes, review['team_mapping_verified'])
    after = score_annotations(labels, candidate_runtimes, review['team_mapping_verified'])
    transitions = _transition_summary(before, after)
    full_audit = change_audit(timelines, samples, before, after)
    reviewer = review['reviewer']
    evidence = ('independent_blinded_human_review_sample' if reviewer['type'] == 'human' and reviewer['independent']
                else 'assistant_or_nonindependent_development_review_only')
    result = dict(schema='temporal_visible_control_comparison023', created_at=datetime.now(timezone.utc).isoformat(),
                  role=role, profile=profile, reviewer=reviewer, evidence_classification=evidence,
                  before=before, after=after, transitions=transitions,
                  acceptance_protocol=protocol,
                  **{f'{role}_acceptance': acceptance_evaluator(before, after, transitions)},
                  labels_sha256=digest(review_file), locked_label_payload_sha256=review['locked_review_sha256'],
                  inputs=input_records, code=code, sources=provenance,
                  frozen_prediction_binding_verified=frozen_binding, predictions_frozen_at=frozen_at,
                  labels_used_for_policy_updates=False, neural_inference_run=False, current_measurement_only=True,
                  sampling_policy=manifest.get('selection_policy'),
                  global_match_accuracy_established=False, official_possession_accuracy_established=False,
                  temporally_independent_samples_assumed=False,
                  limits='Locked reviewed sample only. Assistant review remains non-independent development evidence. '
                         'Geometry exclusions and uncertain/keeper-hand exclusions come from the existing scorer. '
                         'Coverage is not accuracy. No missing measurement, anonymous ID, or model prediction creates a label. '
                         'Control replay FPS excludes cached detection, model inference and video rendering.')
    all_records = list(input_records) + list(code.values())
    for entry in provenance:
        all_records.extend(entry['files'].values()); all_records.extend(entry['models'])
    for record in all_records:
        _check(record)
    # Writing starts only after validation and scoring have completed successfully.
    for sid, (baseline, candidate) in timelines.items():
        for name, timeline in (('baseline', baseline), ('candidate', candidate)):
            destination = output / 'timelines' / sid / name / 'data.json'
            write_new(destination, timeline)
            result.setdefault('output_timelines', {}).setdefault(sid, {})[name] = _record(destination)
    audit_file = output / 'full_run_changes.json'
    write_new(audit_file, full_audit)
    result['full_run_changes'] = dict(**_record(audit_file),
                                     by_source={sid: {key: value for key, value in report.items()
                                                      if key not in ('frames', 'changed_intervals', 'added_assignment_intervals')}
                                                for sid, report in full_audit['sources'].items()})
    write_new(output / 'evaluation.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OLD / 'public_review/manifest.json')
    parser.add_argument('--review', type=Path, default=OLD / 'assistant_review_022/locked_assistant_review.json')
    parser.add_argument('--runs', type=Path, default=OLD / 'private/predictions.json',
                        help='Frozen predictions021 binding, or {created_at, sources: {id: cached paths}}')
    parser.add_argument('--output', type=Path, default=PHASE / 'development_new')
    parser.add_argument('--control-policy', default=DEFAULT_CONTROL_POLICY)
    parser.add_argument('--policy-parameters', type=json.loads, default={})
    parser.add_argument('--profile', default='temporal023')
    parser.add_argument('--role', choices=('development', 'holdout'), default='development')
    args = parser.parse_args(argv)
    result = evaluate(args.manifest, args.review, args.runs, args.output,
                      control_policy=args.control_policy, policy_parameters=args.policy_parameters,
                      profile=args.profile, role=args.role)
    print(json.dumps(dict(role=result['role'], evidence_classification=result['evidence_classification'],
                          before=result['before']['sample_metrics'], after=result['after']['sample_metrics'],
                          acceptance=result[f"{result['role']}_acceptance"]), ensure_ascii=False))


if __name__ == '__main__':
    main()
