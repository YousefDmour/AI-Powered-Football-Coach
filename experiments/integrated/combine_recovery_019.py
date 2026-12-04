"""Combine cached019 measurements with accepted007+010 outputs on CPU.

This creates a reviewable comparison artifact. It does not run inference, train,
interpolate ball positions, or establish the runtime cost of an integrated system.
"""
from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import pandas as pd

from experiments.integrated.evaluate_context_019 import (
    DEFAULT_MODEL_HASHES, _load_run, digest, validate_table, write_new,
)


def combine_frames(baseline, candidate):
    """Keep every existing measurement; use only currently observed additions."""
    numbers = validate_table(baseline)
    if validate_table(candidate) != numbers:
        raise ValueError('Baseline/candidate frame ranges differ')
    columns = list(baseline.columns) + [name for name in candidate if name not in baseline]
    rows, added = [], []
    for before, trial in zip(baseline.to_dict('records'), candidate.to_dict('records')):
        row = dict(before)
        if before['state'] != 'observed' and trial['state'] == 'observed':
            row.update(trial)
            added.append(int(before['source_frame']))
        rows.append(row)
    combined = pd.DataFrame(rows, columns=columns)
    observed = baseline.state.eq('observed')
    pd.testing.assert_frame_equal(baseline.loc[observed].reset_index(drop=True),
        combined.loc[observed, baseline.columns].reset_index(drop=True), check_dtype=False, check_exact=True)
    return combined, added


def _csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError('CSV needs a unique header')
        rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError('Malformed ball CSV row')
        return header, rows


def _write_preserved_csv(baseline, candidate, output, added, fps):
    """Avoid pandas reserialization changing an existing measured coordinate."""
    before_header, before = _csv_rows(baseline)
    trial_header, trial = _csv_rows(candidate)
    header = before_header + [key for key in trial_header if key not in before_header]
    legacy_timestamps = 'time_seconds' not in before_header
    if 'time_seconds' not in header:
        header.append('time_seconds')
    selected = set(added)
    rows = []
    for original, proposal in zip(before, trial):
        frame = int(original['source_frame'])
        row = dict(original)
        if frame in selected:
            row.update(proposal)
        if legacy_timestamps and 'time_seconds' not in row:
            row['time_seconds'] = str(frame/fps)
        rows.append(row)
    with Path(output).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=header, restval='')
        writer.writeheader()
        writer.writerows(rows)
    written_header, written = _csv_rows(output)
    if written_header != header or len(written) != len(before):
        raise AssertionError('Combined CSV shape changed')
    for original, row in zip(before, written):
        if original['state'] == 'observed' and any(row[key] != original[key] for key in before_header):
            raise AssertionError('A baseline observed CSV field changed')
    return legacy_timestamps


def _auxiliary_models(candidate_summary, candidate_metadata):
    models = []
    detector = candidate_metadata['models'].get('fusion_model')
    if detector is None:
        raise ValueError('Candidate requires an explicitly hashed recovery detector')
    models.append(dict(model=detector['path'], sha256=detector['sha256'], role='candidate_ball_detector019'))
    patch = candidate_metadata['models'].get('patch_checkpoint')
    if patch:
        models.append(dict(model=patch['path'], sha256=patch['sha256'], role='candidate_patch_classifier019'))
    for entry in candidate_summary.get('auxiliary_models', []):
        models.append(dict(entry))
    unique = {}
    for row in models:
        unique[(row['sha256'], row['role'])] = row
    return list(unique.values())


def combine(baseline, candidate, output, *, required_models=DEFAULT_MODEL_HASHES):
    baseline, candidate, output = map(lambda path: Path(path).resolve(), (baseline, candidate, output))
    if output.exists():
        raise FileExistsError('Preserve previous combined comparison')
    before, old_summary, old_metadata = _load_run(baseline, allow_missing_timestamps=True)
    proposed, candidate_summary, candidate_metadata = _load_run(candidate)
    if any(old_summary.get(key) != value for key, value in required_models.items()):
        raise ValueError('Baseline is not the accepted007+010 checkpoint pair')
    if old_summary.get('patch_recovery') or old_summary.get('auxiliary_models'):
        raise ValueError('Baseline must be the accepted pair without experimental additions')
    if candidate_summary.get('model_sha256') != old_summary['model_sha256']:
        raise ValueError('Candidate must preserve the accepted primary detector')
    if candidate_summary.get('fusion_model_sha256') == old_summary['fusion_model_sha256']:
        raise ValueError('Candidate must explicitly identify its new recovery detector')
    for key in ('source_sha256', 'source_start_frame', 'processed_frames', 'source_fps'):
        if old_metadata[key] != candidate_metadata[key]:
            raise ValueError(f'Baseline/candidate provenance differs: {key}')
    _, added = combine_frames(before, proposed)
    auxiliary_models = _auxiliary_models(candidate_summary, candidate_metadata)
    output.mkdir(parents=True)
    tracks = output/'ball_tracks.csv'
    legacy_timestamps = _write_preserved_csv(baseline/'ball_tracks.csv', candidate/'ball_tracks.csv',
        tracks, added, old_metadata['source_fps'])
    combined = pd.read_csv(tracks)
    validate_table(combined, start=old_metadata['source_start_frame'], count=old_metadata['processed_frames'], fps=old_metadata['source_fps'])
    # Every added position must equal the original current candidate measurement.
    for frame in added:
        actual = combined.loc[combined.source_frame.eq(frame)].iloc[0]
        proposal = proposed.loc[proposed.source_frame.eq(frame)].iloc[0]
        if actual.state != 'observed' or actual.x != proposal.x or actual.y != proposal.y:
            raise AssertionError('Combined addition differs from measured candidate center')
    for metadata in (old_metadata, candidate_metadata):
        for path_key, hash_key in [('source', 'source_sha256'), ('summary', 'summary_sha256'), ('tracks', 'tracks_sha256')]:
            if digest(metadata[path_key]) != metadata[hash_key]:
                raise ValueError(f'Input changed during combination: {path_key}')
    summary = copy.deepcopy(old_summary)
    timing_keys = ('wall_seconds', 'processing_fps', 'fusion_inference_frames')
    baseline_runtime = {key: summary.pop(key) for key in timing_keys if key in summary}
    summary.update(
        state_counts=combined.state.value_counts().to_dict(),
        auxiliary_models=auxiliary_models,
        auxiliary_patch_recovery=copy.deepcopy(candidate_summary.get('patch_recovery')),
        auxiliary_added_frames=added,
        auxiliary_addition_count=len(added),
        baseline_observed_outputs_unchanged=True,
        baseline_observed_csv_fields_preserved=True,
        timing=dict(status='unavailable_for_cached_combination', inference_performed=False,
            combined_wall_seconds=None, combined_processing_fps=None,
            limits='Cached CPU overlay; baseline and candidate inference times are not an integrated combined runtime.'),
        baseline_runtime_metadata=baseline_runtime,
        cached_comparison_only=True,
        overlay_video_generated=False,
        production_enabled=False,
        source_timestamps_added_for_legacy_csv=legacy_timestamps,
        combination=dict(schema='context019_cached_auxiliary_v1',
            baseline_directory=str(baseline), baseline_tracks_sha256=old_metadata['tracks_sha256'],
            baseline_summary_sha256=old_metadata['summary_sha256'],
            candidate_directory=str(candidate), candidate_tracks_sha256=candidate_metadata['tracks_sha256'],
            candidate_summary_sha256=candidate_metadata['summary_sha256'],
            candidate_models=candidate_metadata['models'], combined_tracks_sha256=digest(tracks),
            script_sha256=digest(__file__),
            policy='Preserve every baseline observed row. Add only a currently observed candidate to a baseline unobserved frame; never interpolate positions.'),
    )
    summary['limits'] = str(summary.get('limits', '')) + ' Cached019 auxiliary comparison; no combined runtime, new accuracy, official possession or real-time claim is established.'
    write_new(output/'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    summary = combine(args.baseline, args.candidate, args.output)
    print(dict(added_frames=summary['auxiliary_added_frames'],
        baseline_observed_outputs_unchanged=True, combined_runtime='unavailable'))


if __name__ == '__main__':
    main()
