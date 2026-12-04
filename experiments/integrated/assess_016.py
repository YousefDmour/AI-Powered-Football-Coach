"""Source-bound assessment of the frozen 30-second integrated replay.

All labels enter after inference. Control coverage and wrong-ball input risks
are diagnostics, never official possession or ground-truth ownership accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from experiments.player_tracking.score_candidates import references
from vision.evaluate_ball import evaluate as evaluate_ball
from vision.player_tracking_metrics import evaluate as evaluate_people
from vision.video_dashboard import load_timeline

ROOT = Path(__file__).resolve().parents[2]
TEAMS = ('team_a', 'team_b')
FIELD_ROLES = ('player team left', 'player team right')


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def ratio(value, total):
    return value / total if total else None


def verify_model(summary, key='model', hash_key='model_sha256'):
    location = summary.get(key)
    expected = summary.get(hash_key)
    if not location or not expected or digest(location) != expected:
        raise ValueError(f'Model provenance mismatch for {key}')
    return {'path': str(Path(location).resolve()), 'sha256': expected}


def verify_table(table, count, fps, *, complete):
    if not {'source_frame', 'time_seconds'}.issubset(table.columns):
        raise ValueError('Track tables need source_frame and time_seconds')
    frames = table.source_frame.to_numpy(dtype=float)
    if any(not math.isfinite(n) or n != int(n) or not 0 <= n < count for n in frames):
        raise ValueError('Invalid source frame in track table')
    if any(right < left for left, right in zip(frames, frames[1:])):
        raise ValueError('Track tables must retain source order')
    if complete and list(frames) != list(range(count)):
        raise ValueError('Ball timeline must contain every source frame exactly once')
    for frame, timestamp in zip(frames, table.time_seconds):
        if not math.isfinite(float(timestamp)) or not math.isclose(float(timestamp), frame/fps, abs_tol=1e-6, rel_tol=0):
            raise ValueError('Track timestamp does not match its source frame')


def confirmed_episodes(frames, fps, cuts=()):
    """Contiguous confirmed (team, anonymous ID) episodes, reset at every cut."""
    cuts = set(cuts)
    result, active = [], None
    for row in frames:
        number = int(row['source_frame'])
        control = row['possession']
        owner = (control['team'], control.get('track_id'))
        resolved = owner[0] in TEAMS
        if resolved and not owner[1]:
            raise ValueError('Resolved control requires a valid anonymous track ID')
        continuing = (active is not None and resolved and number not in cuts
                      and number == active['end_frame']+1
                      and owner == (active['team'], active['track_id']))
        if not continuing:
            if active is not None:
                active['seconds'] = active['frame_count']/fps
                result.append(active)
            active = None
            if resolved:
                active = dict(start_frame=number, end_frame=number, frame_count=0,
                              team=owner[0], track_id=owner[1])
        if active is not None:
            active['end_frame'] = number
            active['frame_count'] += 1
    if active is not None:
        active['seconds'] = active['frame_count']/fps
        result.append(active)
    expected = sum(row['possession']['team'] in TEAMS for row in frames)
    if sum(row['frame_count'] for row in result) != expected:
        raise AssertionError('Control episode frame counts do not reconcile')
    return result


def control_statistics(frames, fps, cuts=(), *, verify_prefix=False):
    teams, reasons = Counter(), Counter()
    observed = 0
    owner_changes_without_gap = 0
    previous = None
    cuts = set(cuts)
    for index, row in enumerate(frames):
        number = int(row['source_frame'])
        control = row['possession']
        team = control['team']
        if team not in (*TEAMS, 'unknown'):
            raise ValueError('Unexpected control team')
        teams[team] += 1
        reasons[control['reason']] += 1
        observed += row['ball'] is not None
        owner = (team, control.get('track_id')) if team in TEAMS else None
        if owner is not None and row['ball'] is None:
            raise AssertionError('Resolved control must have a current measured ball')
        if owner is not None and previous is not None and number not in cuts and owner != previous:
            owner_changes_without_gap += 1
        previous = owner
        if verify_prefix:
            recorded = control['frames']
            if recorded != {name: teams[name] for name in (*TEAMS, 'unknown')}:
                raise AssertionError('Control cumulative counters differ from source prefix')
            resolved = teams['team_a']+teams['team_b']
            if not math.isclose(control['control_coverage'], resolved/(index+1), abs_tol=1e-12):
                raise AssertionError('Control prefix coverage denominator differs')
    total = len(frames)
    resolved = teams['team_a']+teams['team_b']
    if sum(teams.values()) != total or sum(reasons.values()) != total:
        raise AssertionError('Control frame denominators do not reconcile')
    episodes = confirmed_episodes(frames, fps, cuts)
    return dict(processed_frames=total, source_seconds=total/fps,
                observed_ball_frames=observed, observed_ball_coverage=ratio(observed, total),
                resolved_control_frames=resolved, unresolved_control_frames=teams['unknown'],
                resolved_control_coverage=ratio(resolved, total),
                resolved_control_fraction_of_observed_ball_frames=ratio(resolved, observed),
                team_frames={name: teams[name] for name in (*TEAMS, 'unknown')},
                reason_counts=dict(reasons), confirmed_ownership_episode_count=len(episodes),
                confirmed_ownership_episodes=episodes,
                adjacent_confirmed_owner_changes=owner_changes_without_gap,
                limits='Visible-foot-control heuristic only. These are output coverage and continuity diagnostics, not ground-truth possession or ownership accuracy.')


def team_role_consistency(person_score, labels):
    """Choose one global label bijection offline, never feed it into inference."""
    details = [row for row in person_score['details'] if row['expected_role'] in FIELD_ROLES]
    matrix = {team: {role: 0 for role in FIELD_ROLES} for team in TEAMS}
    predicted_labels = Counter()
    for row in details:
        team, role = row['predicted_team'], row['expected_role']
        predicted_labels[team or 'missing'] += 1
        if team in TEAMS:
            matrix[team][role] += 1
    mappings = [dict(zip(TEAMS, FIELD_ROLES)), dict(zip(TEAMS, reversed(FIELD_ROLES)))]
    mapping_scores = [sum(matrix[team][mapping[team]] for team in TEAMS) for mapping in mappings]
    chosen = 0 if mapping_scores[0] >= mapping_scores[1] else 1
    assigned = sum(sum(values.values()) for values in matrix.values())
    expected = sum(row['role'] in FIELD_ROLES for row in labels)
    correct = mapping_scores[chosen]
    if assigned > len(details) or len(details) > expected or correct > assigned:
        raise AssertionError('Team-role denominators do not reconcile')
    return dict(ground_truth_field_player_boxes=expected,
                matched_field_player_boxes=len(details), assigned_matched_field_player_boxes=assigned,
                correct_assigned_field_player_boxes=correct,
                assigned_coverage_on_matched_field_players=ratio(assigned, len(details)),
                assigned_coverage_on_all_gt_field_players=ratio(assigned, expected),
                assigned_team_accuracy_after_global_offline_mapping=ratio(correct, assigned),
                correct_team_coverage_on_all_gt_field_players=ratio(correct, expected),
                predicted_label_counts=dict(predicted_labels), confusion=matrix,
                global_offline_mapping=mappings[chosen], mapping_correct_counts=mapping_scores,
                mapping_tied=mapping_scores[0] == mapping_scores[1],
                limits='Field players only; referees and goalkeepers excluded. A/B colors have arbitrary names. One global best A/B-to-left/right bijection is selected after inference solely for evaluation; it is not runtime team calibration or independent team-label validation.')


def context_comparison(with_context, without_context):
    changed, direct_veto, lost, gained, changed_owner = [], [], [], [], []
    transitions = Counter()
    for current, baseline in zip(with_context, without_context):
        if current['source_frame'] != baseline['source_frame']:
            raise ValueError('Context comparison timelines differ')
        number = current['source_frame']
        a, b = current['possession'], baseline['possession']
        resolved_a, resolved_b = a['team'] in TEAMS, b['team'] in TEAMS
        if a['reason'] == 'context_contested':
            direct_veto.append(number)
        if resolved_b and not resolved_a:
            lost.append(number)
        if resolved_a and not resolved_b:
            gained.append(number)
        if resolved_a and resolved_b and (a['team'], a['track_id']) != (b['team'], b['track_id']):
            changed_owner.append(number)
        if (a['team'], a.get('track_id'), a['reason']) != (b['team'], b.get('track_id'), b['reason']):
            changed.append(number)
            transitions[f"{b['reason']} -> {a['reason']}"] += 1
    return dict(changed_output_frames=len(changed), changed_frame_numbers=changed,
                direct_context_veto_frames=len(direct_veto), direct_context_veto_frame_numbers=direct_veto,
                resolved_without_context_but_unresolved_with=len(lost), lost_control_frame_numbers=lost,
                unresolved_without_context_but_resolved_with=len(gained), gained_control_frame_numbers=gained,
                changed_confirmed_owner_frames=len(changed_owner), changed_owner_frame_numbers=changed_owner,
                reason_transitions=dict(transitions),
                limits='Ablation of current-frame context veto and its downstream causal confirmation history. More or fewer resolved frames is not a possession-accuracy measurement.')


def ball_input_control_risk(frames, labels, fps, cuts=(), tolerance=20):
    truth = {row['source_frame']: row for row in labels}
    wrong, correct, uncertain_controlled = [], 0, 0
    visible_controlled = 0
    for row in frames:
        if row['possession']['team'] not in TEAMS:
            continue
        reference = truth[row['source_frame']]
        if reference['visibility'] != 'visible':
            uncertain_controlled += 1
            continue
        visible_controlled += 1
        if row['ball'] is None:
            raise AssertionError('Controlled frame has no measured ball')
        error = math.dist((row['ball']['x'], row['ball']['y']), reference['center'])
        if error <= tolerance:
            correct += 1
        else:
            wrong.append(dict(source_frame=row['source_frame'], error_pixels=error,
                              team=row['possession']['team'], track_id=row['possession']['track_id']))
    episodes, active = [], None
    cuts = set(cuts)
    for row in wrong:
        continuing = (active is not None and row['source_frame'] == active['end_frame']+1
                      and row['source_frame'] not in cuts
                      and (row['team'], row['track_id']) == (active['team'], active['track_id']))
        if not continuing:
            if active is not None:
                episodes.append(active)
            active = dict(start_frame=row['source_frame'], end_frame=row['source_frame'],
                          frame_count=0, seconds=0, team=row['team'], track_id=row['track_id'],
                          maximum_error_pixels=0.)
        active['end_frame'] = row['source_frame']
        active['frame_count'] += 1
        active['seconds'] = active['frame_count']/fps
        active['maximum_error_pixels'] = max(active['maximum_error_pixels'], row['error_pixels'])
    if active is not None:
        episodes.append(active)
    if correct+len(wrong) != visible_controlled or sum(r['frame_count'] for r in episodes) != len(wrong):
        raise AssertionError('Wrong-ball input proxy counts do not reconcile')
    return dict(provider_visible_assigned_control_frames=visible_controlled,
                within_tolerance_ball_input_frames=correct,
                wrong_ball_position_assigned_control_frames=len(wrong),
                wrong_ball_input_fraction_among_visible_controlled=ratio(len(wrong), visible_controlled),
                assigned_control_on_uncertain_provider_ball_frames=uncertain_controlled,
                tolerance_pixels=tolerance, wrong_ball_input_episodes=episodes,
                wrong_ball_input_details=wrong,
                limits='Proxy for unsafe control input: assigned control while measured ball center is farther than20px from provider center. It is NOT possession ground truth, correct-owner accuracy, or proof that a within-tolerance ball is controlled. Provider-uncertain frames are unscored.')


def compact_person(score):
    keys = ('ground_truth_boxes', 'prediction_boxes', 'matched_boxes', 'missed_boxes',
            'unmatched_predictions', 'detection_recall', 'detection_precision',
            'id_switches', 'fragments', 'identity_collisions', 'identity_purity')
    return {name: score[name] for name in keys}


def compact_ball(score):
    return {name: value for name, value in score.items() if name not in ('details', 'limits')}


def assess(replay, sequence=191, *, expected_frames=750, players_csv=None):
    replay = Path(replay).resolve()
    people_path = Path(players_csv).resolve() if players_csv is not None else replay/'players/tracks.csv'
    ball_path = replay/'ball/ball_tracks.csv'
    people_summary = read_json(people_path.with_name('summary.json'))
    ball_summary = read_json(ball_path.with_name('summary.json'))
    labels, provider = references(sequence)
    count, fps = len(provider['frames']), float(provider['fps'])
    if count != expected_frames or [row['source_frame'] for row in provider['frames']] != list(range(count)):
        raise ValueError(f'Provider manifest must contain exactly0..{expected_frames-1}')
    source = Path(ball_summary['source']).resolve()
    for summary in (people_summary, ball_summary):
        if (Path(summary['source']).resolve() != source
                or summary.get('source_sha256') != provider['source_sha256']
                or digest(source) != summary['source_sha256']
                or summary.get('source_start_frame') != 0
                or summary.get('processed_frames') != count
                or not math.isclose(float(summary['source_fps']), fps, abs_tol=.001)):
            raise ValueError('Replay source/window differs from frozen provider manifest')
    if people_summary.get('stride') != 1:
        raise ValueError('Person replay must use every source frame')
    if Path(ball_summary['cached_players_csv']).resolve() != people_path:
        raise ValueError('Ball replay did not use the assessed player cache')
    models = dict(person=verify_model(people_summary), ball=verify_model(ball_summary))
    if ball_summary.get('fusion_model'):
        models['fusion'] = verify_model(ball_summary, 'fusion_model', 'fusion_model_sha256')
    if ball_summary.get('recovery_model'):
        models['recovery'] = verify_model(ball_summary, 'recovery_model', 'recovery_model_sha256')
    patch_metadata=ball_summary.get('patch_recovery')
    if patch_metadata:
        if digest(patch_metadata['checkpoint'])!=patch_metadata['checkpoint_sha256']:raise ValueError('Patch model provenance mismatch')
        models['patch']=patch_metadata
    original_hashes = {str(path): digest(path) for path in (people_path, ball_path)}
    for path, summary in ((people_path, people_summary), (ball_path, ball_summary)):
        if summary.get('tracks_sha256') and summary['tracks_sha256'] != original_hashes[str(path)]:
            raise ValueError('Recorded track hash differs from assessed track file')
    people, balls = pd.read_csv(people_path), pd.read_csv(ball_path)
    verify_table(people, count, fps, complete=False)
    verify_table(balls, count, fps, complete=True)
    cuts = sorted(set(people_summary.get('scene_cuts', [])) | set(ball_summary.get('scene_cuts', [])))
    if any(type(n) is not int or not 0 <= n < count for n in cuts):
        raise ValueError('Invalid replay scene cut')
    timeline = load_timeline(people_path, ball_path)
    no_context = load_timeline(people_path, ball_path, use_control_context=False)
    frames = timeline['frames']
    if [row['source_frame'] for row in frames] != list(range(count)):
        raise ValueError('Exported timeline is incomplete')
    bundle = replay/'bundle/data.json'
    if bundle.exists() and read_json(bundle) != timeline:
        raise ValueError('Saved dashboard bundle differs from recomputed causal timeline')
    person_score = evaluate_people(people, labels, evaluated_frames=range(count), scene_cuts=cuts)
    ball_labels_path = ROOT/f'outputs/vision/provider_validation_{sequence}/labels.json'
    ball_labels = read_json(ball_labels_path)
    if ball_labels['source_sha256'] != provider['source_sha256']:
        raise ValueError('Ball reference source differs from provider source')
    if [row['source_frame'] for row in ball_labels['frames']] != list(range(count)):
        raise ValueError('Provider ball references must cover the exact replay timeline')
    if any(row['visibility'] not in ('visible', 'uncertain') for row in ball_labels['frames']):
        raise ValueError('This assessment expects provider-visible/uncertain labels, not true absence labels')
    ball_score = evaluate_ball(balls, ball_labels['frames'])
    ball_score['limits'] = ('Provider-labelled ball centers on a fresh sequence from previously evaluated game11. '
                            'Missing/multiple provider ball labels are uncertain and excluded. No true absence labels: '
                            'global ball precision, false visibility on absent balls and possession accuracy are not established.')
    control = control_statistics(frames, fps, cuts, verify_prefix=True)
    control['without_context'] = control_statistics(no_context['frames'], fps, cuts, verify_prefix=True)
    context = context_comparison(frames, no_context['frames'])
    startup_count = min(count, max(3, math.ceil(.24*fps)))
    initial = people.loc[people.source_frame.lt(startup_count)]
    first = people.loc[people.source_frame.eq(0)]
    known = people.loc[people.team.isin(TEAMS)]
    startup = dict(first_frame_label_counts={str(k): int(v) for k, v in first.team.value_counts(dropna=False).items()},
                   startup_window_frames=startup_count,
                   startup_window_label_counts={str(k): int(v) for k, v in initial.team.value_counts(dropna=False).items()},
                   first_assigned_team_source_frame=int(known.source_frame.min()) if len(known) else None,
                   limits='Unknown initialization can be deliberate causal vote confirmation; it is not automatically a wrong opposing-team label.')
    segments = []
    boundaries = sorted(set([0, *cuts, count]))
    for start, stop in zip(boundaries, boundaries[1:]):
        segment_people = people.loc[people.source_frame.between(start, stop-1)]
        segment_labels = [row for row in labels if start <= row['source_frame'] < stop]
        segment_balls = balls.loc[balls.source_frame.between(start, stop-1)]
        segment_ball_labels = [row for row in ball_labels['frames'] if start <= row['source_frame'] < stop]
        segment_person_score = evaluate_people(segment_people, segment_labels, evaluated_frames=range(start, stop), scene_cuts=())
        segment_ball_score = evaluate_ball(segment_balls, segment_ball_labels)
        segments.append(dict(start_frame=start, end_frame=stop-1, frame_count=stop-start,
                             person=compact_person(segment_person_score), ball=compact_ball(segment_ball_score),
                             control=control_statistics(frames[start:stop], fps, cuts)))
    if sum(row['frame_count'] for row in segments) != count:
        raise AssertionError('Scene segment frame counts do not reconcile')
    if ball_score['visible_annotated_frames']+ball_score['uncertain_frames_excluded'] != count:
        raise AssertionError('Provider ball visibility denominator does not reconcile')
    context_path = ball_path.with_name('control_context.json')
    context_data = read_json(context_path) if context_path.exists() else None
    if context_data:
        context['examined_frames'] = len(context_data['records'])
        context['conflict_record_frames'] = sum(bool(row['conflicts']) for row in context_data['records'])
    for path, expected in original_hashes.items():
        if digest(path) != expected:
            raise ValueError('A track file changed during assessment')
    wall = sum(float(s.get('wall_seconds', 0)) for s in (people_summary, ball_summary))
    if context_data:
        wall += float(context_data.get('wall_seconds', 0))
    return dict(sequence=provider['sequence'], game_id=provider['game_id'], replay=str(replay),
                source_sha256=provider['source_sha256'], processed_frames=count, source_fps=fps,
                source_seconds=count/fps, scene_cuts=cuts,
                provenance=dict(models=models, source=str(source), tracks_sha256=original_hashes,
                    people_summary_sha256=digest(people_path.with_name('summary.json')),
                    ball_summary_sha256=digest(ball_path.with_name('summary.json')),
                    provider_manifest_sha256=digest(ROOT/f'outputs/vision/provider_validation_{sequence}/manifest.json'),
                    provider_gt_sha256=provider['provider_gt_sha256'], gameinfo_sha256=provider['gameinfo_sha256'],
                    ball_labels_sha256=digest(ball_labels_path),
                    context_sha256=digest(context_path) if context_path.exists() else None,
                    bundle_sha256=digest(bundle) if bundle.exists() else None,
                    saved_bundle_matches_recomputed_timeline=bundle.exists(),
                    assessment_module_sha256=digest(Path(__file__))),
                person=person_score, ball=ball_score, team_role_consistency=team_role_consistency(person_score, labels),
                control=control, context_veto_impact=context, initial_team_startup=startup,
                wrong_ball_input_control_risk=ball_input_control_risk(frames, ball_labels['frames'], fps, cuts),
                per_segment=segments,
                timing=dict(recorded_serial_person_ball_context_seconds=wall,
                    serial_stage_fps_excluding_bundle_encoding=ratio(count, wall),
                    limits='Sum of recorded person, ball and context stage durations; excludes bundle video conversion and orchestration. Not full-system latency or real-time proof.'),
                limits='Fresh-sequence same-game regression, not unseen-game or full-match validation. '
                       'No labels enter runtime inference. Team mapping is an offline diagnostic. '
                       'Control coverage/episodes and wrong-ball-input proxy are not official possession or ground-truth ownership accuracy.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--players',type=Path,help='Explicit existing person cache used by the ball run')
    parser.add_argument('--sequence', type=int, default=191)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new assessment output to preserve earlier evidence')
    report = assess(args.replay, args.sequence,players_csv=args.players)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(output=str(args.output.resolve()), person=compact_person(report['person']),
                          ball=compact_ball(report['ball']),
                          resolved_control_frames=report['control']['resolved_control_frames'],
                          wrong_ball_input_control_frames=report['wrong_ball_input_control_risk']['wrong_ball_position_assigned_control_frames']), indent=2))


if __name__ == '__main__':
    main()
