"""Assess 019 development replays without cached timing or addition-label claims.

Historical 016 assessment remains unchanged. References enter only its verified
post-inference scoring; purple review markers come from measured output CSVs.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import pandas as pd

from experiments.integrated import assess_016 as base
from experiments.integrated.evaluate_context_019 import DEFAULT_MODEL_HASHES, _load_run, _model_files, validate_table, write_new

CLASSIFIER_ORIGINS = {'active_patch_019', 'scored_ball_recovery_019', 'scored_ball_recovery_018'}


def _seconds(summary, name):
    if summary is None or 'wall_seconds' not in summary:
        return None
    value = summary['wall_seconds']
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} recorded stage duration must be a finite nonnegative number')
    return float(value) if value > 0 else None


def _cached(summary):
    if not summary:
        return False
    timing = summary.get('timing') or {}
    return (summary.get('cached_comparison_only') is True
            or timing.get('inference_performed') is False
            or 'cached' in str(timing.get('status', '')).lower())


def stage_timing(people, ball, context, count):
    summaries = {'person': people, 'ball': ball, 'context': context}
    recorded = {name: _seconds(summary, name) for name, summary in summaries.items()}
    cached = [name for name, summary in summaries.items() if _cached(summary)]
    missing = [name for name, value in recorded.items() if value is None]
    complete = not cached and not missing
    total = sum(recorded.values()) if complete else None
    return dict(
        status='recorded_serial_stages_only' if complete else
               'unavailable_for_cached_comparison' if cached else 'unavailable_missing_stage_times',
        recorded_serial_person_ball_context_seconds=total,
        serial_stage_fps_excluding_bundle_encoding=count/total if total is not None else None,
        recorded_stage_seconds=recorded, cached_stages=cached, missing_or_nonpositive_stage_times=missing,
        ball_stage_scope='Recorded ball-stage inference/rendering with cached people; excludes person inference and full-system latency.',
        limits=('Sum of independently recorded person, ball and context stages; excludes bundle conversion and orchestration. '
                'This narrow serial-stage rate is not full-system latency or real-time proof.' if complete else
                'Integrated timing is unavailable for this cached or incompletely timed comparison. Individual recorded durations '
                'describe their original narrow stages; no combined FPS is established.'))


def addition_frames(ball_path, ball_summary, report, baseline007010=None):
    """Find current measured additions; never use provider/reference positions."""
    current = pd.read_csv(ball_path)
    start, count = ball_summary['source_start_frame'], report['processed_frames']
    fps = report['source_fps']
    validate_table(current, start=start, count=count, fps=fps)
    if baseline007010 is None:
        # Origin-only markers cannot establish additions over the accepted pair.
        mask = current.state.eq('observed') & current.get('origin', pd.Series(index=current.index, dtype=object)).isin(CLASSIFIER_ORIGINS)
        frames = current.loc[mask, 'source_frame'].astype(int).tolist()
        return frames, dict(method='actual_classifier_origin_only', baseline007010=None,
            limits='These markers identify measured classifier-origin outputs. Supply --baseline007010 to establish additions over the accepted pair.')
    baseline = Path(baseline007010).resolve()
    if baseline.is_file():
        if baseline.name != 'ball_tracks.csv':
            raise ValueError('Baseline CSV must be named ball_tracks.csv beside its source-bound summary')
        baseline = baseline.parent
    before, summary, metadata = _load_run(baseline)
    if any(summary.get(key) != expected for key, expected in DEFAULT_MODEL_HASHES.items()):
        raise ValueError('Review baseline must be the accepted 007+010 checkpoint pair')
    if summary.get('patch_recovery') or summary.get('auxiliary_models'):
        raise ValueError('Review baseline must not contain experimental additions')
    for key, expected in [('source_sha256', report['source_sha256']), ('source_start_frame', start), ('processed_frames', count)]:
        if metadata[key] != expected:
            raise ValueError(f'Review baseline source/window mismatch: {key}')
    if not math.isclose(metadata['source_fps'], fps, rel_tol=0, abs_tol=1e-6):
        raise ValueError('Review baseline source/window mismatch: source_fps')
    if before.source_frame.tolist() != current.source_frame.tolist():
        raise ValueError('Review baseline timeline differs from current measurements')
    mask = current.state.eq('observed') & before.state.ne('observed')
    frames = current.loc[mask, 'source_frame'].astype(int).tolist()
    for path_key, hash_key in [('source', 'source_sha256'), ('summary', 'summary_sha256'), ('tracks', 'tracks_sha256')]:
        if base.digest(metadata[path_key]) != metadata[hash_key]:
            raise ValueError('Review baseline changed during addition derivation')
    return frames, dict(method='current_observed_minus_verified_007010_observed', baseline007010=metadata,
        limits='Markers show currently observed outputs absent from the supplied accepted baseline. They are not proof of correct ball positions or preserved baseline detections.')


def assess(replay, sequence=191, *, expected_frames=750, players_csv=None, baseline007010=None):
    replay = Path(replay).resolve()
    ball_path = replay/'ball/ball_tracks.csv'
    people_path = Path(players_csv).resolve() if players_csv is not None else replay/'players/tracks.csv'
    people_summary_path, ball_summary_path = people_path.with_name('summary.json'), ball_path.with_name('summary.json')
    context_path = ball_path.with_name('control_context.json')
    files = [people_summary_path, ball_summary_path, people_path, ball_path]
    if context_path.exists():
        files.append(context_path)
    hashes = {str(path): base.digest(path) for path in files}
    people_summary, ball_summary = base.read_json(people_summary_path), base.read_json(ball_summary_path)
    # The historical assessor knows only primary/fusion/CNN checkpoints. Bind
    # every new auxiliary checkpoint before its scoring, then recheck after it.
    verified_models = _model_files(ball_summary)
    for model in verified_models.get('auxiliary_models', []):
        hashes[model['path']] = model['sha256']
    context = base.read_json(context_path) if context_path.exists() else None
    # Invalid explicit durations fail clearly; absent durations remain unavailable.
    timing = stage_timing(people_summary, ball_summary, context, expected_frames)
    report = copy.deepcopy(base.assess(replay, sequence, expected_frames=expected_frames, players_csv=players_csv))
    frames, additions = addition_frames(ball_path, ball_summary, report, baseline007010)
    report.update(experiment='context_019', patch_added_frames=frames,
                  patch_added_frame_count=len(frames), addition_review=additions, timing=timing)
    report['evaluation_scope'] = dict(
        classification='known_game_development_regression', sequence=report['sequence'], game_id=report['game_id'],
        repeated_sequence=sequence == 191,
        limits=('Sequence 191 has already been evaluated during development.' if sequence == 191 else
                'Prior sequence exposure is not established by this wrapper; its source game is already used in development.')
               + ' This is not an untouched-game or full-match benchmark.')
    report['ball']['limits'] = (
        'Provider-labelled ball centers on a known-game development/regression sequence. '
        'Missing/multiple provider labels are uncertain and excluded; localized provider annotation errors may remain. '
        'True absence labels, global ball precision, official possession and ownership accuracy are not established.')
    report['limits'] = (
        'Known-game development/regression assessment. '
        + ('Sequence 191 is repeatedly evaluated. ' if sequence == 191 else '')
        +         'No labels enter runtime inference. Team mapping is an offline diagnostic. '
        'Control coverage, episodes and wrong-ball-input proxy are not official possession or ground-truth ownership accuracy.')
    if 'auxiliary_models' in verified_models:
        report['provenance'].setdefault('models', {})['auxiliary_models'] = copy.deepcopy(verified_models['auxiliary_models'])
    report['provenance'].update(assessment_019_module_sha256=base.digest(Path(__file__)),
                                assessment_019_inputs_sha256=hashes)
    for path, expected in hashes.items():
        if base.digest(path) != expected:
            raise ValueError('An assessed input changed during 019 review derivation')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--players', type=Path, help='Actual existing person cache used by this ball run')
    parser.add_argument('--sequence', type=int, default=191)
    parser.add_argument('--expected-frames', type=int, default=750)
    parser.add_argument('--baseline007010', '--baseline', dest='baseline007010', type=Path,
                        help='Accepted 007+010 ball CSV directory (or ball_tracks.csv) for verified addition markers')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError('Preserve the earlier assessment output')
    if args.expected_frames < 1:
        parser.error('--expected-frames must be positive')
    report = assess(args.replay, args.sequence, expected_frames=args.expected_frames,
                    players_csv=args.players, baseline007010=args.baseline007010)
    write_new(args.output, report)
    print(json.dumps(dict(output=str(args.output.resolve()), patch_added_frames=report['patch_added_frames'],
                          timing_status=report['timing']['status'], production_enabled=False)))


if __name__ == '__main__':
    main()
