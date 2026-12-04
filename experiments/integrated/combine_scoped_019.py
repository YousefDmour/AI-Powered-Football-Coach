"""CPU diagnostic: only019 recovery roles may supplement accepted007+010.

The original mixed replacement benchmark is preserved. Eligibility is global,
role-based and independent of GT: candidate primary007 measurements are excluded
on every frame, regardless of whether the measurement happened to be correct.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
import json
from pathlib import Path

import pandas as pd

from experiments.integrated.combine_recovery_019 import combine
from experiments.integrated.evaluate_context_019 import (
    DEFAULT_MODEL_HASHES, _load_run, digest, integer, validate_table, write_new,
)

ALLOWED_ORIGINS = frozenset({'expanded_recovery', 'scored_ball_recovery_019'})


def scope_rows(baseline, candidate):
    """Return observed candidate indices allowed by model role, without labels."""
    numbers = validate_table(baseline)
    if validate_table(candidate) != numbers:
        raise ValueError('Baseline/candidate timelines differ')
    eligible, discarded, excluded_primary, excluded_primary_additions = [], [], [], []
    origins = Counter()
    gap_origins = Counter()
    for old, proposed in zip(baseline.to_dict('records'), candidate.to_dict('records')):
        if proposed['state'] != 'observed':
            continue
        number = integer(proposed['source_frame'], 'source_frame')
        origin = proposed.get('origin')
        role = origin if isinstance(origin, str) else 'missing_origin'
        origins[role] += 1
        if old['state'] != 'observed':
            gap_origins[role] += 1
        if origin in ALLOWED_ORIGINS:
            eligible.append(number)
        else:
            discarded.append(number)
            if origin == 'primary_model':
                excluded_primary.append(number)
                if old['state'] != 'observed':
                    excluded_primary_additions.append(number)
    return dict(allowed_origins=sorted(ALLOWED_ORIGINS), eligible_observed_frames=eligible,
        discarded_observed_frames=discarded, discarded_primary_frames=excluded_primary,
        discarded_otherwise_addable_primary_frames=excluded_primary_additions,
        candidate_observed_origins=dict(origins), candidate_gap_observed_origins=dict(gap_origins))


def combine_scoped(baseline, candidate, output, *, required_models=DEFAULT_MODEL_HASHES):
    baseline, candidate, output = map(lambda p: Path(p).resolve(), (baseline, candidate, output))
    filtered = output.with_name(output.name+'_scope_input')
    if output.exists() or filtered.exists():
        raise FileExistsError('Preserve prior scoped diagnostic artifacts')
    old, old_summary, old_meta = _load_run(baseline, allow_missing_timestamps=True)
    new, new_summary, new_meta = _load_run(candidate)
    if any(old_summary.get(k) != v for k,v in required_models.items()):
        raise ValueError('Scope baseline must be the accepted007+010 pair')
    if new_summary.get('model_sha256') != old_summary['model_sha256']:
        raise ValueError('Scope candidate must retain the accepted primary checkpoint')
    if not new_summary.get('fusion_model_sha256') or new_summary['fusion_model_sha256'] == old_summary['fusion_model_sha256']:
        raise ValueError('Scope candidate requires an explicitly different recovery checkpoint')
    for key in ('source_sha256','source_start_frame','processed_frames','source_fps'):
        if old_meta[key] != new_meta[key]:
            raise ValueError(f'Scope input provenance differs: {key}')
    scope = scope_rows(old,new)
    legacy = bool(old_summary.get('historical_baseline_sha256') and not old_summary.get('cached_players_csv'))
    person_context = dict(
        baseline_cached_players_csv=old_summary.get('cached_players_csv'),
        candidate_cached_players_csv=new_summary.get('cached_players_csv'),
        historical_baseline_sha256=old_summary.get('historical_baseline_sha256'),
        historical_staging_note=old_summary.get('staging_note'),
        legacy_context_mismatch=legacy,
        context_equality_verified=(not legacy and old_summary.get('cached_players_csv') == new_summary.get('cached_players_csv')),
        note='Historical outputs can include internally inferred people not represented by the staged cached_players_csv field. Primary007 reruns are therefore ineligible regardless of location/correctness; no historical context was reconstructed here.' if legacy else 'Primary007 reruns remain ineligible even when recorded person-cache paths match.')
    scope.update(schema='context019_global_recovery_role_scope',
        policy='Only expanded_recovery or scored_ball_recovery_019 observed candidates can fill original007+010 gaps. Exclude primary_model globally, never using frame IDs, positions or GT.',
        source_sha256=old_meta['source_sha256'],baseline_tracks_sha256=old_meta['tracks_sha256'],
        unfiltered_candidate_directory=str(candidate),unfiltered_candidate_tracks_sha256=new_meta['tracks_sha256'],
        unfiltered_candidate_summary_sha256=new_meta['summary_sha256'], person_context=person_context,
        script_sha256=digest(__file__),ground_truth_used_for_eligibility=False,no_inference=True,
        design_stage='Post-benchmark diagnostic role scoping. The mixed benchmark remains preserved; an actual third-fallback runtime and further validation are still required.',
        production_enabled=False)
    discarded = set(scope['discarded_observed_frames'])
    with (candidate/'ball_tracks.csv').open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);header=list(reader.fieldnames);rows=list(reader)
    for row in rows:
        if integer(row['source_frame'],'source_frame') in discarded:
            row.update(state='unknown',x='',y='')
            for key in ('confidence','origin','appearance_score'):
                if key in header:row[key]=''
            if 'model_disagreement' in header:row['model_disagreement']='False'
            if 'candidate_count' in header:row['candidate_count']='0'
    filtered.mkdir(parents=True)
    with (filtered/'ball_tracks.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=header);writer.writeheader();writer.writerows(rows)
    filtered_summary=copy.deepcopy(new_summary)
    for key in ('wall_seconds','processing_fps'):
        filtered_summary.pop(key,None)
    filtered_summary.update(state_counts=pd.read_csv(filtered/'ball_tracks.csv').state.value_counts().to_dict(),
        role_scope=scope,cached_comparison_only=True,production_enabled=False,
        timing=dict(status='cached_role_scope_not_integrated_runtime',combined_wall_seconds=None,combined_processing_fps=None))
    write_new(filtered/'summary.json',filtered_summary)
    for metadata in (old_meta,new_meta):
        if digest(metadata['tracks']) != metadata['tracks_sha256'] or digest(metadata['summary']) != metadata['summary_sha256']:
            raise ValueError('Original input changed during role scoping')
    result=combine(baseline,filtered,output,required_models=required_models)
    result['candidate_role_scope']=scope
    result['candidate_role_scope_input']=dict(directory=str(filtered),summary_sha256=digest(filtered/'summary.json'),tracks_sha256=digest(filtered/'ball_tracks.csv'))
    with (output/'summary.json').open('w',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    write_new(output/'role_scope.json',scope)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv);result=combine_scoped(**vars(args))
    print(dict(added_frames=result['auxiliary_added_frames'],discarded_primary_additions=result['candidate_role_scope']['discarded_otherwise_addable_primary_frames'],
        legacy_context_mismatch=result['candidate_role_scope']['person_context']['legacy_context_mismatch'],production_enabled=False))


if __name__=='__main__':main()
