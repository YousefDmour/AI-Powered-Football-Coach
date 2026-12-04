"""019 appearance scores on existing007+010 small-white rejected proposals.

No YOLO inference or GT labels are used. Policies and both validation-selected
points are frozen before external scoring; deployment proposals differ from the
019-mined negatives used during classifier validation.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.integrated.evaluate_context_019 import (
    ROOT, DEFAULT_MODEL_HASHES, _load_run, digest, integer, read_json, validate_table, write_new,
)
from experiments.integrated.scored_ball_recovery_018 import ScoredBallRecovery

BASE = ROOT/'outputs/vision/context_019'
TRAIN_BASE = ROOT/'outputs/ball_training/context_019/patch'
PROTOCOL = BASE/'active_protocol.json'
SELECTION = TRAIN_BASE/'ablation_selection.json'
ALLOWED_TRAINING = (TRAIN_BASE/'training', TRAIN_BASE/'white_only/training')
RAW_CASES = {
    '191': 'outputs/vision/airborne_017/development_measurements.json',
    'hard200': 'outputs/vision/patch_018/hard/200/raw.json',
    'absence75': 'outputs/vision/patch_018/hard/absence75/raw.json',
    'absence94': 'outputs/vision/patch_018/hard/absence94/raw.json',
    'absence224': 'outputs/vision/patch_018/hard/absence224/raw.json',
    '187': 'outputs/vision/patch_018/regression/187/raw.json',
    '149': 'outputs/vision/patch_018/regression/149/raw.json',
    '116': 'outputs/vision/patch_018/regression/116/raw.json',
    'local325': 'outputs/vision/patch_018/regression/local325/raw.json',
    'local600': 'outputs/vision/patch_018/regression/local600/raw.json',
    '192': 'outputs/vision/patch_018/reserved192/evaluation/raw.json',
}
POLICY = dict(input_scope='small_white_ball AND NOT valid_ball, measured current source pixels',
    pairing='007primary versus010recovery;960+1280proposals pooled per model; correlated evidence',
    minimum_raw_confidence=.1, minimum_stronger_raw_confidence=.2,
    minimum_pair_iou=.4, maximum_pair_center_distance=8, confirmation_frames=3,
    maximum_source_step=85, appearance_ambiguity_margin=.05,
    existing_observed_priority=True, interpolate_positions=False)


def verify_raw(cache_file, *, expected_models=None):
    """Validate recorded measurements and every bound source/cache dependency."""
    expected_models = dict(DEFAULT_MODEL_HASHES if expected_models is None else expected_models)
    cache_file = Path(cache_file).resolve()
    cache = read_json(cache_file)
    if cache['model_sha256'] != list(expected_models.values()):
        raise ValueError('Raw cache is not the pinned007+010 model pair')
    if cache.get('scales') != [960,1280] or cache.get('confidence_floor') != .05:
        raise ValueError('Raw measurement settings differ')
    if 'passes small_white_ball and fails valid_ball' not in cache.get('prefilter', ''):
        raise ValueError('Raw cache must contain the small-white rejected proposals')
    source, baseline = Path(cache['source']), Path(cache['baseline_tracks'])
    if digest(source) != cache['source_sha256'] or digest(baseline) != cache['baseline_tracks_sha256']:
        raise ValueError('Raw source/baseline hash mismatch')
    for file, expected in cache['people_sha256'].items():
        if digest(file) != expected:
            raise ValueError('Raw people cache hash mismatch')
    table, summary, metadata = _load_run(baseline.parent, allow_missing_timestamps=True)
    if any(summary.get(k) != v for k,v in expected_models.items()):
        raise ValueError('Raw baseline checkpoint provenance differs')
    for key in ('source_sha256','source_start_frame','processed_frames','source_fps'):
        if cache[key] != metadata[key]:
            raise ValueError(f'Raw baseline timeline differs: {key}')
    numbers = table.source_frame.tolist()
    if [r['source_frame'] for r in cache['records']] != numbers:
        raise ValueError('Raw records must cover the consecutive baseline timeline')
    for row in cache['records']:
        integer(row['source_frame'], 'source_frame')
        if not isinstance(row.get('cut'), bool):
            raise ValueError('Raw cut marker must be boolean')
        for key in ('first','second'):
            if not isinstance(row[key], list):
                raise ValueError('Raw candidate stream must be a list')
            for candidate in row[key]:
                box = candidate.get('bbox')
                if not isinstance(box, (list,tuple)) or len(box) != 4:
                    raise ValueError('Raw candidate requires a measured bounding box')
                box = tuple(float(v) for v in box)
                confidence = float(candidate['confidence'])
                if (not all(math.isfinite(v) for v in (*box,confidence)) or box[2] <= box[0]
                        or box[3] <= box[1] or not .05 <= confidence <= 1
                        or candidate.get('imgsz') not in (960,1280)):
                    raise ValueError('Invalid raw measured candidate')
    return cache, table, summary, metadata


def freeze_protocol(output=PROTOCOL, *, root=ROOT, cases=RAW_CASES, expected_models=None,
                    allowed_training=ALLOWED_TRAINING, selection=SELECTION, source_manifest=None):
    source_manifest = Path(source_manifest or ROOT/'outputs/ball_training/context_019/manifest.json')
    required = dict(DEFAULT_MODEL_HASHES if expected_models is None else expected_models)
    inputs = {}
    for name, relative in cases.items():
        path = (Path(root)/relative).resolve()
        _, _, _, baseline = verify_raw(path, expected_models=required)
        inputs[name] = dict(raw=str(path), raw_sha256=digest(path), baseline=baseline)
    result = dict(schema='active_patch019_frozen_policy', created_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=digest(__file__), association_code_sha256=digest(Path(__file__).with_name('scored_ball_recovery_018.py')),
        source_manifest=str(source_manifest.resolve()), source_manifest_sha256=digest(source_manifest),
        model_sha256=list(required.values()), policy=POLICY, variants=['strict','one_percent'],
        allowed_training_roots=[str(Path(p).resolve()) for p in allowed_training],
        ablation_selection=str(Path(selection).resolve()),
        selection_policy='Use each preselected point in ablation_selection.json only. Main/white-only selection uses game9 qualification, non-green TP, common NG+green TP and threshold; never external video feedback.',
        inputs=inputs, reserved196='No existing007+010 raw cache yet; not included or inferred by this utility.',
        distribution_shift='019CNN validation hard negatives were mined using detector019; deployment uses correlated007+010 small-white rejected proposals. Validation FP rates do not establish deployment precision; every known-case safety/review gate remains mandatory.',
        evaluation_order=['hard200','absence75','absence94','absence224','187','149','116','local325','local600','191','192'],
        runtime_adapter='Existing vision.ball_patch_recovery.PatchRecovery;018schema release bound to019CNN and007+010hashes. Runtime parity must still be checked before promotion.',
        frozen_before_external_tests=True, no_yolo_inference=True, production_enabled=False)
    write_new(output, result)
    return result


def load_protocol(path):
    protocol = read_json(path)
    if protocol.get('schema') != 'active_patch019_frozen_policy' or protocol.get('policy') != POLICY:
        raise ValueError('Active deployment protocol differs')
    if protocol['script_sha256'] != digest(__file__):
        raise ValueError('Active scorer changed after policy freeze')
    if protocol['association_code_sha256'] != digest(Path(__file__).with_name('scored_ball_recovery_018.py')):
        raise ValueError('Active association gate changed')
    if digest(protocol['source_manifest']) != protocol['source_manifest_sha256']:
        raise ValueError('Frozen019 source manifest changed')
    return protocol


def load_point(training, variant, protocol, *, selection_file=None):
    if variant not in ('strict','one_percent'):
        raise ValueError('Only the two preselected validation points are allowed')
    training = Path(training).resolve()
    if str(training) not in protocol['allowed_training_roots']:
        raise ValueError('Unapproved CNN training root')
    selection_file = Path(selection_file or protocol['ablation_selection'])
    selection = read_json(selection_file)
    if (selection.get('schema') != 'context_patch_ablation_selection_019'
            or selection.get('frozen_before_external_tests') is not True
            or selection.get('source_manifest_sha256') != protocol['source_manifest_sha256']):
        raise ValueError('Ablation selection must be frozen on the same source before external tests')
    if set(selection['points']) != {'strict','one_percent'}:
        raise ValueError('Both operating points must be preselected')
    chosen = selection['points'][variant]
    if Path(chosen['selected_training_root']).resolve() != training:
        raise ValueError('Training root is not the validation-selected variant')
    points_file, result_file = training/'operating_points.json', training/'result.json'
    points, result = read_json(points_file), read_json(result_file)
    if digest(points_file) != chosen['operating_points_sha256'] or result['operating_points_sha256'] != digest(points_file):
        raise ValueError('Operating points hash mismatch')
    if (points.get('frozen_before_external_tests') is not True
            or points['source_manifest_sha256'] != protocol['source_manifest_sha256']
            or result['source_manifest_sha256'] != points['source_manifest_sha256']
            or result['dataset_sha256'] != points['dataset_sha256']):
        raise ValueError('Training selection provenance differs')
    point = points['points'][variant]
    selected = point['selected']
    checkpoint = training/('best.pt' if variant=='strict' else 'best_one_percent.pt')
    if (digest(checkpoint) != point['checkpoint_sha256'] or chosen['checkpoint_sha256'] != point['checkpoint_sha256']
            or Path(chosen['checkpoint']).resolve() != checkpoint
            or float(chosen['threshold']) != float(selected['threshold'])
            or chosen['qualified'] != selected['qualified']):
        raise ValueError('Chosen checkpoint or threshold differs from validation')
    threshold = float(selected['threshold'])
    budget = 0 if variant == 'strict' else int(math.floor(.01*int(selected['negative_count'])))
    if (not selected['qualified'] or not math.isfinite(threshold) or not .9 <= threshold <= 1
            or int(selected['negative_count']) < 100 or int(selected['nongreen_true_positive']) < 10
            or not 0 <= int(selected['false_positive']) <= budget):
        raise ValueError('Selected operating point is not qualified')
    metadata = dict(variant=variant, training=str(training), checkpoint=str(checkpoint), checkpoint_sha256=point['checkpoint_sha256'],
        threshold=threshold, operating_points_sha256=digest(points_file), training_result_sha256=digest(result_file),
        patch_manifest_sha256=points['patch_manifest_sha256'], source_manifest_sha256=points['source_manifest_sha256'],
        dataset_sha256=points['dataset_sha256'], ablation_selection=str(selection_file.resolve()),
        ablation_selection_sha256=digest(selection_file), selected_validation_metrics=selected)
    return metadata


def _bound_input(raw, protocol):
    raw = Path(raw).resolve()
    match = [entry for entry in protocol['inputs'].values() if Path(entry['raw']).resolve() == raw]
    if len(match) != 1 or digest(raw) != match[0]['raw_sha256']:
        raise ValueError('Raw input was not frozen in the active policy')
    expected = match[0]['baseline']
    for key, hash_key in [('summary','summary_sha256'),('tracks','tracks_sha256')]:
        if digest(expected[key]) != expected[hash_key]:
            raise ValueError('Frozen active baseline changed')
    return verify_raw(raw, expected_models=dict(zip(DEFAULT_MODEL_HASHES,protocol['model_sha256'])))


def score(raw, training, variant, output, *, protocol_file=PROTOCOL, device='cpu'):
    raw, output = Path(raw).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve previous active scores')
    if device not in ('cpu','cuda:0'):
        raise ValueError('Use explicit cpu or cuda:0 device')
    protocol = load_protocol(protocol_file)
    point = load_point(training, variant, protocol)
    cache, _, _, _ = _bound_input(raw, protocol)
    binding_file = output.with_name(output.stem+'.selection.json')
    binding = dict(point, protocol=str(Path(protocol_file).resolve()), protocol_sha256=digest(protocol_file),
        raw=str(raw), raw_sha256=digest(raw), source_sha256=cache['source_sha256'],
        created_utc=datetime.now(timezone.utc).isoformat(), frozen_before_inference=True,
        variants_preselected=['strict','one_percent'], device=device)
    # Binding is written before importing/initializing the classifier or reading source pixels.
    write_new(binding_file, binding)
    from experiments.ball import run_ball_pilot as runtime
    from experiments.integrated.patch_model_018 import BallPatchClassifier,tensor_patches
    from experiments.integrated.prepare_patch_018 import crop_patch
    from vision.airborne_recovery import small_white_ball
    from vision.ball_tracking import valid_ball
    torch = runtime.torch
    model = BallPatchClassifier().to(device)
    state = torch.load(point['checkpoint'],map_location=device,weights_only=True)
    if (state.get('architecture') != 'BallPatchClassifier96BGR' or state.get('operating_point') != variant
            or float(state['threshold']) != point['threshold']
            or state['source_manifest_sha256'] != point['source_manifest_sha256']
            or state['patch_manifest_sha256'] != point['patch_manifest_sha256']):
        raise ValueError('Checkpoint metadata differs from selected point')
    model.load_state_dict(state['state_dict']);model.eval()
    cap = runtime.cv2.VideoCapture(cache['source'])
    cap.set(runtime.cv2.CAP_PROP_POS_FRAMES,cache['source_start_frame'])
    records, count = [], 0
    try:
        for old in cache['records']:
            ok, image = cap.read()
            if not ok:
                raise ValueError('Source ended during active scoring')
            row = copy.deepcopy(old)
            candidates = row['first']+row['second']
            for candidate in candidates:
                candidate['appearance_score'] = 0.
            selected = [c for c in candidates if c['confidence'] >= .1]
            if any(not small_white_ball(image,c['bbox']) or valid_ball(image,c['bbox']) for c in selected):
                raise ValueError('Recorded proposal no longer matches current small-white prefilter')
            if selected:
                pixels = np.stack([crop_patch(image,c['bbox']) for c in selected])
                with torch.inference_mode():
                    values = model(tensor_patches(pixels,device)).sigmoid().cpu().tolist()
                for candidate,value in zip(selected,values):
                    candidate['appearance_score'] = float(value)
                count += len(selected)
            records.append(row)
    finally:
        cap.release()
    _bound_input(raw,protocol)  # Recheck source/cache bytes after reading current pixels.
    result = dict(cache, records=records, raw_cache=str(raw), raw_cache_sha256=digest(raw),
        patch_checkpoint=point['checkpoint'], patch_checkpoint_sha256=point['checkpoint_sha256'],
        appearance_threshold=point['threshold'], variant=variant, patches_scored=count,
        selection_binding=str(binding_file), selection_binding_sha256=digest(binding_file),
        active_protocol=str(Path(protocol_file).resolve()), active_protocol_sha256=digest(protocol_file),
        policy=POLICY, score_limits=protocol['distribution_shift'])
    write_new(output,result)
    return result


def apply(scored, output):
    scored, output = Path(scored).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve previous active trial')
    cache = read_json(scored)
    protocol = load_protocol(cache['active_protocol'])
    if digest(cache['active_protocol']) != cache['active_protocol_sha256'] or cache['policy'] != POLICY:
        raise ValueError('Frozen active protocol differs')
    raw_cache, before, summary, metadata = _bound_input(cache['raw_cache'],protocol)
    if digest(cache['raw_cache']) != cache['raw_cache_sha256']:
        raise ValueError('Active raw cache changed')
    binding = read_json(cache['selection_binding'])
    if digest(cache['selection_binding']) != cache['selection_binding_sha256']:
        raise ValueError('Active selection binding changed')
    point = load_point(binding['training'],cache['variant'],protocol)
    for key in ('checkpoint','checkpoint_sha256','threshold','operating_points_sha256','ablation_selection_sha256'):
        if binding[key] != point[key]:
            raise ValueError('Selected operating point changed')
    if (cache['appearance_threshold'] != point['threshold'] or cache['patch_checkpoint_sha256'] != point['checkpoint_sha256']
            or digest(cache['patch_checkpoint']) != point['checkpoint_sha256']):
        raise ValueError('Scored checkpoint or threshold changed')
    if [r['source_frame'] for r in cache['records']] != before.source_frame.tolist():
        raise ValueError('Scored timeline differs')
    for key in ('source','source_sha256','baseline_tracks','baseline_tracks_sha256','people_sha256',
                'model_sha256','source_start_frame','processed_frames','source_fps','scales','confidence_floor','prefilter'):
        if cache[key] != raw_cache[key]:
            raise ValueError(f'Scored input provenance differs: {key}')
    tracker = ScoredBallRecovery(point['threshold'])
    recoveries, diagnostics = {}, []
    for original, raw, record in zip(before.to_dict('records'),raw_cache['records'],cache['records']):
        for key in ('source_frame','cut','people'):
            if record[key] != raw[key]:
                raise ValueError('Scored raw frame metadata changed')
        for key in ('first','second'):
            if [{k:v for k,v in c.items() if k!='appearance_score'} for c in record[key]] != raw[key]:
                raise ValueError('Scoring changed measured candidates')
        result = tracker.update(record['source_frame'],record['first'],record['second'],cut=record['cut'])
        added = original['state'] != 'observed' and result['state'] == 'observed'
        if added:
            recoveries[record['source_frame']] = result
        diagnostics.append(dict(source_frame=record['source_frame'],added=added,**tracker.last))
    with Path(cache['baseline_tracks']).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);header=list(reader.fieldnames);rows=list(reader)
    if 'time_seconds' not in header:
        header.append('time_seconds')
    for row in rows:
        frame=integer(row['source_frame'],'source_frame')
        row.setdefault('time_seconds',str(frame/cache['source_fps']))
        if frame in recoveries:
            result=recoveries[frame]
            row.update(state='observed',x=repr(result['x']),y=repr(result['y']),confidence=repr(result['confidence']),origin='active_patch_019')
            if 'model_disagreement' in header:row['model_disagreement']='False'
            if 'candidate_count' in header:row['candidate_count']=str(max(2,int(row['candidate_count'])))
    output.mkdir(parents=True)
    with (output/'ball_tracks.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=header);writer.writeheader();writer.writerows(rows)
    after=pd.read_csv(output/'ball_tracks.csv')
    validate_table(after,start=cache['source_start_frame'],count=cache['processed_frames'],fps=cache['source_fps'])
    selected=before.state.eq('observed')
    pd.testing.assert_frame_equal(before.loc[selected].reset_index(drop=True),after.loc[selected,before.columns].reset_index(drop=True),check_dtype=False,check_exact=True)
    summary=copy.deepcopy(summary)
    old_timing={key:summary.pop(key) for key in ('wall_seconds','processing_fps') if key in summary}
    summary.update(state_counts=after.state.value_counts().to_dict(),patch_added_frames=len(recoveries),
        patch_recovery=dict(schema='active_patch_019',checkpoint=point['checkpoint'],checkpoint_sha256=point['checkpoint_sha256'],
            appearance_threshold=point['threshold'],variant=cache['variant'],classified_patches=cache['patches_scored'],
            classification_frames=cache['processed_frames'],policy=POLICY),
        active_patch_provenance=dict(scored_cache=str(scored),scored_cache_sha256=digest(scored),
            baseline_tracks_sha256=metadata['tracks_sha256'],selection_binding_sha256=cache['selection_binding_sha256'],
            protocol_sha256=cache['active_protocol_sha256'],added_frames=sorted(recoveries),baseline_observed_outputs_unchanged=True),
        baseline_runtime_metadata=old_timing,timing=dict(status='cached_replay_not_integrated_runtime',combined_wall_seconds=None,combined_processing_fps=None),
        cached_comparison_only=True,production_enabled=False)
    write_new(output/'summary.json',summary);write_new(output/'diagnostics.json',diagnostics)
    return summary


def release(training, variant, output, *, protocol_file=PROTOCOL):
    protocol=load_protocol(protocol_file);point=load_point(training,variant,protocol)
    config=dict(schema='ball_patch_recovery_018',primary_sha256=protocol['model_sha256'][0],fusion_sha256=protocol['model_sha256'][1],
        checkpoint=point['checkpoint'],checkpoint_sha256=point['checkpoint_sha256'],appearance_threshold=point['threshold'],
        experiment='active_patch_019',variant=variant,active_protocol_sha256=digest(protocol_file),
        ablation_selection_sha256=point['ablation_selection_sha256'],production_enabled=False,
        limits='Experimental adapter configuration only. Existing007+010 proposal shift and per-case runtime regression must pass before promotion.')
    write_new(output,config)
    return config


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    f=sub.add_parser('freeze');f.add_argument('--output',type=Path,default=PROTOCOL)
    s=sub.add_parser('score');s.add_argument('--raw',type=Path,required=True);s.add_argument('--training',type=Path,required=True)
    s.add_argument('--variant',choices=['strict','one_percent'],required=True);s.add_argument('--output',type=Path,required=True)
    s.add_argument('--protocol-file',type=Path,default=PROTOCOL);s.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    a=sub.add_parser('apply');a.add_argument('--scored',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    r=sub.add_parser('release');r.add_argument('--training',type=Path,required=True);r.add_argument('--variant',choices=['strict','one_percent'],required=True)
    r.add_argument('--output',type=Path,required=True);r.add_argument('--protocol-file',type=Path,default=PROTOCOL)
    args=vars(parser.parse_args(argv));action=args.pop('action')
    result=freeze_protocol(**args) if action=='freeze' else score(**args) if action=='score' else apply(**args) if action=='apply' else release(**args)
    print({key:result[key] for key in ('patches_scored','patch_added_frames','production_enabled') if key in result})


if __name__=='__main__':main()
