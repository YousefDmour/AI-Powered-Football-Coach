"""Evaluate frozen causal velocity stitching on unchanged baseline detections.

This runner never decodes images or invokes the detector. It verifies source,
model and baseline provenance, then reassociates saved rows using only past
measured positions. Reference labels enter only the final scoring stage.
"""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.ball import run_ball_pilot as p
from experiments.player_tracking.score_candidates import references
from vision.evaluate_tracking import evaluate as sparse_evaluate
from vision.player_tracking_metrics import evaluate
from vision.team_colors import StableTeamSmoother
from vision.track_players import summarize

ROOT = p.ROOT / 'outputs/vision/player_tracking_015'
POLICY = dict(max_gap_seconds=.4, min_observations=5,
              min_new_detection_confidence=.4, min_projected_iou=.2,
              max_center_distance_per_height=.3, height_ratio_range=[.5, 2.],
              ambiguity_margin=.1,
              established_native_identity_retained=True)


def _integer(value, name, minimum=0):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be an integer')
    number = float(value)
    if not math.isfinite(number) or number != int(number) or number < minimum:
        raise ValueError(f'Invalid {name}')
    return int(number)


def reassign(directory, output):
    from vision.player_velocity_stitch import VelocityPlayerStitcher

    directory, output = Path(directory).resolve(), Path(output).resolve()
    if directory == output:
        raise ValueError('Velocity output must differ from native baseline')
    native_path, summary_path = directory/'tracks.csv', directory/'summary.json'
    baseline = pd.read_csv(native_path)
    native_summary = p.read_json(summary_path)
    source, model = Path(native_summary['source']), Path(native_summary['model'])
    if p.digest(source) != native_summary['source_sha256']:
        raise ValueError('Source changed since baseline tracking')
    if p.digest(model) != native_summary['model_sha256']:
        raise ValueError('Detector model changed since baseline tracking')
    start = _integer(native_summary['source_start_frame'], 'source_start_frame')
    count = _integer(native_summary['processed_frames'], 'processed_frames', minimum=1)
    fps = float(native_summary['source_fps'])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid source FPS')
    if native_summary.get('stride') != 1:
        raise ValueError('Velocity experiment requires consecutive stride-one baseline')
    required = {'source_frame', 'track_id', 'team', 'raw_team', 'x1', 'y1', 'x2', 'y2',
                'detection_confidence', 'shirt_support'}
    if not required.issubset(baseline.columns):
        raise ValueError(f'Missing baseline fields: {sorted(required-set(baseline.columns))}')
    frames = baseline['source_frame'].to_numpy(dtype=float)
    if (not np.isfinite(frames).all() or (frames != np.floor(frames)).any()
            or (np.diff(frames) < 0).any() or (frames < start).any()
            or (frames >= start+count).any()):
        raise ValueError('Baseline rows must be ordered inside the frozen frame range')
    cuts = {_integer(n, 'scene cut') for n in native_summary['scene_cuts']}
    if any(n < start or n >= start+count for n in cuts):
        raise ValueError('Scene cut outside frozen baseline range')
    groups = {int(frame): group.to_dict('records') for frame, group in baseline.groupby('source_frame', sort=False)}
    tracker = VelocityPlayerStitcher(fps)
    smoother = StableTeamSmoother(fps)
    rows, update_seconds = [], []
    wall_start = time.perf_counter()
    for frame in range(start, start+count):
        native_rows = groups.get(frame, [])
        tick = time.perf_counter()
        changed = tracker.update(frame, native_rows, cut=frame in cuts)
        update_seconds.append(time.perf_counter()-tick)
        if len(changed) != len(native_rows):
            raise AssertionError('Velocity stitcher changed measured box count')
        if frame in cuts:
            smoother.reset()
        for before, after in zip(native_rows, changed):
            for key, value in before.items():
                if key == 'track_id':
                    continue
                other = after[key]
                if not ((pd.isna(value) and pd.isna(other)) or value == other):
                    raise AssertionError(f'Velocity stitcher changed native field {key}')
            copied = dict(after)
            copied['native_track_id'] = before['track_id']
            copied['team'] = smoother.update(copied['track_id'], copied['raw_team'], frame) if pd.notna(copied['track_id']) else 'unknown'
            rows.append(copied)
    wall_seconds = time.perf_counter()-wall_start
    reassigned = pd.DataFrame(rows, columns=[*baseline.columns, 'native_track_id'])
    if len(reassigned) != len(baseline):
        raise AssertionError('Velocity reassociation changed total detection count')
    fixed = [column for column in baseline.columns if column not in {'track_id', 'team'}]
    pd.testing.assert_frame_equal(baseline[fixed], reassigned[fixed], check_exact=True, check_dtype=False)
    if reassigned.dropna(subset=['track_id']).duplicated(['source_frame', 'track_id']).any():
        raise AssertionError('Velocity reassociation emitted duplicate current canonical IDs')
    diagnostic_rows = reassigned.dropna(subset=['track_id']).rename(columns={'source_frame':'frame'}).copy()
    diagnostic_rows['frame'] -= start
    summary = dict(native_summary)
    summary.update(summarize(diagnostic_rows, count))
    module_path = p.ROOT/'vision/player_velocity_stitch.py'
    summary.update(
        identity_method='native_velocity_stitch', identity_policy=POLICY,
        identity_stitch_events=tracker.stitch_count, identity_stitch_splits=tracker.split_count,
        identity_reset_count=tracker.reset_count, identity_algorithm_summary=tracker.summary(),
        native_tracks=str(native_path), native_tracks_sha256=p.digest(native_path),
        native_summary_sha256=p.digest(summary_path), velocity_module_sha256=p.digest(module_path),
        measured_box_values_and_order_unchanged=True,
        input_measured_boxes=len(baseline), output_measured_boxes=len(reassigned),
        velocity_mean_update_ms=round(float(np.mean(update_seconds))*1000, 6),
        velocity_p95_update_ms=round(float(np.percentile(update_seconds,95))*1000, 6),
        velocity_total_update_seconds=round(sum(update_seconds),6),
        velocity_reassignment_wall_seconds=round(wall_seconds,6),
        team_assigned_detections=int(reassigned.team.isin(['team_a','team_b']).sum()),
        label_counts=reassigned.team.value_counts().to_dict(),
        notes='Frozen causal native-ID stitching on measured detections. No predicted boxes emitted. Anonymous IDs; kit classification remains clip-specific. Timing excludes detector and image decode; inherited processing_fps is the original detector run, not velocity end-to-end speed.')
    output.mkdir(parents=True, exist_ok=True)
    reassigned.to_csv(output/'tracks.csv', index=False)
    summary['tracks_sha256'] = p.digest(output/'tracks.csv')
    p.write_json(output/'summary.json', summary)
    return baseline, reassigned, summary, tracker.events


def benchmark(case, fresh_sequence=116):
    directory, output = ROOT/case/'baseline', ROOT/case/'velocity'
    baseline, velocity, summary, events = reassign(directory, output)
    report = dict(case=case, source_sha256=summary['source_sha256'], model_sha256=summary['model_sha256'],
                  native_tracks_sha256=summary['native_tracks_sha256'],
                  native_summary_sha256=summary['native_summary_sha256'],
                  velocity_tracks_sha256=summary['tracks_sha256'],
                  velocity_module_sha256=summary['velocity_module_sha256'],
                  identity_policy=POLICY, stitch_events=summary['identity_stitch_events'],
                  stitch_splits=summary['identity_stitch_splits'],
                  measured_box_values_and_order_unchanged=True,
                  input_measured_boxes=len(baseline), output_measured_boxes=len(velocity),
                  events=events, velocity_summary=summary,
                  limits='Short fixed-clip causal identity diagnostics. Not official MOT scoring, full-match accuracy or named-player identification. Ground truth is used only for scoring; this runner selects no production setting.')
    if case in {'provider', 'reserved', 'fresh'}:
        labels, meta = references({'provider':187, 'reserved':149, 'fresh':fresh_sequence}[case])
        start, count = summary['source_start_frame'], summary['processed_frames']
        if summary['source_sha256'] != meta['source_sha256'] or start != 0 or count != len(meta['frames']):
            raise ValueError('Velocity baseline differs from the frozen provider source/window')
        report.update(sequence=meta['sequence'], game_id=meta['game_id'],
                      provider_gt_sha256=meta['provider_gt_sha256'], gameinfo_sha256=meta['gameinfo_sha256'])
        for name, frame in [('baseline',baseline), ('velocity',velocity)]:
            report[name] = evaluate(frame, labels, evaluated_frames=range(count), scene_cuts=summary['scene_cuts'])
        for key in ['ground_truth_boxes', 'prediction_boxes', 'matched_boxes', 'missed_boxes',
                    'unmatched_predictions', 'detection_recall', 'detection_precision']:
            if report['baseline'][key] != report['velocity'][key]:
                raise AssertionError(f'Unchanged detector boxes produced different detection metric: {key}')
    elif case == 'manual':
        annotation = p.ROOT/'data/annotations/heldout_players_300_539.json'
        frozen = p.read_json(p.ROOT/'data/validation/heldout_300_539.json')
        if summary['source_sha256'] != frozen['sha256']['data/videos/sample.mp4']:
            raise ValueError('Manual annotation source changed')
        labels = p.read_json(annotation)['frames']
        report['annotation_sha256'] = p.digest(annotation)
        for name, frame in [('baseline',baseline), ('velocity',velocity)]:
            report[name] = sparse_evaluate(frame,labels)
        report['limits'] += ' Sparse partial assistant-reviewed labels are diagnostic; unlabelled detections are not false positives and switches between samples are unobserved.'
    else:
        native_summary = p.read_json(directory/'summary.json')
        keys = ['unique_ids', 'median_len', 'max_len', 'det_per_frame']
        report['baseline'] = {k:native_summary[k] for k in keys}
        report['velocity'] = {k:summary[k] for k in keys}
        report['limits'] += ' No dense identity reference on this local clip; fewer IDs alone do not demonstrate improved accuracy.'
    p.write_json(ROOT/case/'velocity_scores.json', report)
    printable = ['matched_boxes', 'detection_recall', 'detection_precision', 'id_switches', 'fragments',
                 'identity_purity', 'identity_collisions', 'correct_kit_labels', 'observed_player_id_changes',
                 'player_identity_transitions_checked', 'unique_ids', 'median_len']
    for name in ['baseline','velocity']:
        print(case,name,{k:report[name][k] for k in printable if k in report[name]},flush=True)
    print(case, 'events',report['stitch_events'],'splits',report['stitch_splits'],flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['provider','reserved','fresh','manual','local'],required=True)
    parser.add_argument('--fresh-sequence',type=int,default=116)
    args = parser.parse_args()
    benchmark(args.case,args.fresh_sequence)


if __name__ == '__main__':
    main()
