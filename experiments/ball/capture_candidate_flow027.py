"""Detached detector-call telemetry for the fixed exposed081 ball pipeline.

This module does not change tracking policies, choose a ball point or load ball
reference coordinates. Importing it initializes no detector or torch runtime.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PHASE026 = ROOT / 'outputs/vision/ball_head_026'
PHASE027 = ROOT / 'outputs/vision/ball_recovery_027'
PROTOCOL = PHASE027 / 'telemetry_protocol027.json'
SCOPE_CORRECTION = PHASE027 / 'telemetry_scope_correction027.json'
SCOPE_CORRECTION_SHA256 = 'dd9228da788368914d04f265444c64a98a4fdabe1a7c9ef6c6aff4c937e28563'
PROTOCOL_SHA256 = 'a1e36d24835f12ddd47a239f24c5c904e07272d83e455f48704d2a567f32685a'
FREEZE_SHA256 = '3d1ddbb74bbeefdd968bb66469e1a6f06d515cf86f5a4c9413780fcce9162acb'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def file_record(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def frame_digest(frame):
    import numpy as np
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError('Detector audit requires an original uint8 BGR source frame')
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


class FrameIndex(dict):
    """Digest-to-frame lookup with source decoding metadata, never image pixels."""
    metadata = None
    records = None


def build_frame_index(video, start_frame, frame_count, *, expected_source_sha256=None,
                      expected_fps=None):
    """Decode the requested source window once; reject duplicate pixel hashes."""
    import cv2
    if type(start_frame) is not int or start_frame < 0 or type(frame_count) is not int or frame_count < 1:
        raise ValueError('Invalid audit source window')
    source = file_record(video)
    if expected_source_sha256 and source['sha256'] != expected_source_sha256:
        raise ValueError('Original audit source SHA256 mismatch')
    cap = cv2.VideoCapture(source['path'])
    index, records = FrameIndex(), []
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open original audit video')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or (expected_fps is not None and abs(fps-expected_fps) > .001):
            raise ValueError('Audit source FPS mismatch')
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        shape = None
        for number in range(start_frame, start_frame+frame_count):
            before = cap.get(cv2.CAP_PROP_POS_FRAMES)
            ok, frame = cap.read()
            after = cap.get(cv2.CAP_PROP_POS_FRAMES)
            if not ok or abs(before-number)>1e-6 or abs(after-number-1)>1e-6:
                raise ValueError(f'Cannot decode exact original source frame {number}')
            key = frame_digest(frame)
            if key in index:
                raise ValueError(f'Ambiguous duplicate source BGR hash at frames {index[key]} and {number}')
            if shape is None:
                shape = list(frame.shape)
            if list(frame.shape) != shape:
                raise ValueError('Source frame geometry changed')
            index[key] = number
            records.append(dict(source_frame=number, frame_bgr_sha256=key,
                                opencv_position_before_read=before, opencv_position_after_read=after))
        index.metadata = dict(source=source, source_start_frame=start_frame, processed_frames=frame_count,
                              source_fps=fps, frame_shape_hwc=shape)
        index.records = records
    finally:
        cap.release()
    if digest(video) != source['sha256']:
        raise ValueError('Original source changed during predecode')
    return index


class DetectCapture:
    """Temporarily observe the original detect function without replacing results.

    frame_index maps exact full-source BGR SHA256 to source_frame. model_records
    maps checkpoint path to {path, sha256, role}; roles are primary/fusion/auxiliary.
    Existing caller lists are passed to the original callable unchanged, and only
    their appended suffixes are copied into .calls. Source versus emission frames
    remain distinct for bounded deferred recovery work.
    """
    def __init__(self, module, frame_index, model_records):
        if not frame_index or any(type(n) is not int or n < 0 for n in frame_index.values()):
            raise ValueError('Invalid frame index')
        if len(set(frame_index.values())) != len(frame_index):
            raise ValueError('Ambiguous source frame mapping')
        if any(not isinstance(k,str) or len(k)!=64 for k in frame_index):
            raise ValueError('Invalid frame BGR hash')
        self.module, self.frame_index = module, dict(frame_index)
        self.models = {}
        for key, value in model_records.items():
            record = deepcopy(value)
            path = Path(record.get('path', key)).resolve()
            if Path(key).resolve() != path or record.get('role') not in ('primary','fusion','auxiliary'):
                raise ValueError('Invalid audit model identity/role')
            if str(path) in self.models:
                raise ValueError('Duplicate audit model identity')
            record['path'] = str(path)
            self.models[str(path)] = record
        if not self.models:
            raise ValueError('No audit model inventory')
        self.calls, self.verification_errors = [], []
        self._original, self._current, self._active = None, None, False
        self._model_stats = {}

    def _verify_models(self, *, full=False):
        for key, record in self.models.items():
            path = Path(key)
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if full or self._model_stats.get(key) != signature:
                if digest(path) != record.get('sha256'):
                    raise ValueError(f'Audit checkpoint SHA256 mismatch: {path}')
                self._model_stats[key] = signature

    def __enter__(self):
        if self._active:
            raise ValueError('Audit context already active')
        self._verify_models(full=True)
        original = self.module.detect
        if getattr(original, '_candidate_capture027', False):
            raise ValueError('Nested detector audit context is unsupported')
        self._original = original
        def observed(*args, **kwargs):
            return self._observe(*args, **kwargs)
        observed._candidate_capture027 = True
        self.module.detect = observed
        self._active = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.module.detect = self._original
        self._active = False
        try:
            self._verify_models(full=True)
        except (OSError, ValueError) as error:
            self.verification_errors.append(str(error))
            if exc_type is None:
                raise
        return False

    def _observe(self, *args, **kwargs):
        detector = args[0] if args else kwargs.get('detector')
        frame = args[1] if len(args)>1 else kwargs.get('frame')
        checkpoint = getattr(detector, 'ckpt_path', None)
        if checkpoint is None or str(Path(checkpoint).resolve()) not in self.models:
            raise ValueError('Detector checkpoint is not in the pinned audit inventory')
        model = self.models[str(Path(checkpoint).resolve())]
        self._verify_models()
        key = frame_digest(frame)
        if key not in self.frame_index:
            raise ValueError('Detector pixels are not an exact predecoded source frame')
        number = self.frame_index[key]
        if model['role'] == 'primary':
            if self._current is not None and number < self._current:
                raise ValueError('Current primary source frames cannot move backwards')
            self._current = number
        if self._current is None or number > self._current:
            raise ValueError('Recovery measurement precedes its current primary frame')
        bound = inspect.signature(self._original).bind(*args, **kwargs)
        bound.apply_defaults()
        raw = bound.arguments.get('raw_candidates')
        caller_requested_raw = raw is not None
        if raw is None:
            raw = []
            bound.arguments['raw_candidates'] = raw
        raw_start = len(raw)
        closeups = bound.arguments.get('closeups')
        off_pitch = bound.arguments.get('off_pitch')
        close_start = len(closeups) if closeups is not None else 0
        off_start = len(off_pitch) if off_pitch is not None else 0
        crop = bound.arguments.get('crop')
        image = frame if crop is None else frame[crop[1]:crop[3], crop[0]:crop[2]]
        row = dict(call_index=len(self.calls), source_frame=number, emitted_at_frame=self._current,
                   deferred_history=number<self._current, frame_bgr_sha256=key,
                   frame_shape_hwc=list(frame.shape), model=deepcopy(model),
                   detector_image_bgr_sha256=frame_digest(image),
                   detector_image_shape_hwc=list(image.shape),
                   imgsz=bound.arguments.get('imgsz'), ball_class=bound.arguments.get('ball_class'),
                   crop=list(bound.arguments['crop']) if bound.arguments.get('crop') is not None else None,
                   edge_guard=bound.arguments.get('edge_guard'), succeeded=False,
                   requested_pools=dict(raw=True,caller_raw=caller_requested_raw,
                                        closeup=closeups is not None,off_pitch=off_pitch is not None),
                   closeup_pool_requested=closeups is not None,
                   off_pitch_pool_requested=off_pitch is not None,
                   raw_candidates=[], regular_candidates=[], closeup_candidates=[], off_pitch_candidates=[])
        try:
            result = self._original(*bound.args, **bound.kwargs)
            row['regular_candidates'] = deepcopy(result)
            row['succeeded'] = True
            return result
        except BaseException as error:
            row['error_type'], row['error'] = type(error).__name__, str(error)
            raise
        finally:
            row['raw_candidates'] = deepcopy(raw[raw_start:])
            row['closeup_candidates'] = deepcopy(closeups[close_start:]) if closeups is not None else []
            row['off_pitch_candidates'] = deepcopy(off_pitch[off_start:]) if off_pitch is not None else []
            observer = getattr(self.module,'inference_device',None)
            backend = getattr(getattr(detector,'predictor',None),'model',None)
            try:
                row['inference_device_observer'] = str(observer(detector)) if callable(observer) else 'unreported'
            except Exception:
                row['inference_device_observer'] = 'unreported'
            row['predictor_backend_device'] = str(getattr(backend,'device','unreported'))
            row['predictor_backend_class'] = f'{type(backend).__module__}.{type(backend).__name__}'
            self.calls.append(row)


def _check_records(records):
    for name, record in records.items():
        if digest(record['path']) != record['sha256']:
            raise ValueError(f'Audit input/model/code SHA256 mismatch: {name}')


def _preflight(output):
    """Pin the exposed fixed recipe and inputs before any runtime/model import."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Audit output already exists: {output}')
    if digest(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError('Predeclared telemetry protocol SHA256 mismatch')
    protocol = read_json(PROTOCOL)
    if digest(SCOPE_CORRECTION) != SCOPE_CORRECTION_SHA256:
        raise ValueError('Telemetry scope supplement SHA256 mismatch')
    correction = read_json(SCOPE_CORRECTION)
    if correction.get('original_protocol_sha256') != PROTOCOL_SHA256:
        raise ValueError('Telemetry scope supplement does not bind the protocol')
    expected = dict(source_start_frame=0, processed_frames=300, source_fps=25,
                    search='association_verified', imgsz=960, fusion_policy='demand', quality_mode='edge')
    if protocol.get('fixed_run') != expected:
        raise ValueError('Unsupported fixed audit recipe')
    inputs = deepcopy(protocol['inputs'])
    _check_records(inputs)
    inputs['protocol'] = file_record(PROTOCOL)
    inputs['scope_correction'] = file_record(SCOPE_CORRECTION)
    inputs['capture_module'] = file_record(__file__)
    freeze_path = PHASE026/'candidate_v2/final_freeze.json'
    if digest(freeze_path) != FREEZE_SHA256:
        raise ValueError('Frozen026 candidate manifest changed')
    inputs['candidate_freeze'] = file_record(freeze_path)
    frozen = read_json(freeze_path)
    # The later additive dashboard bridge is irrelevant to ball NN selection.
    # Its preserved as-run snapshot remains available; this CLI imports no UI.
    for name, record in frozen['files'].items():
        if name != 'vision/video_dashboard.py':
            inputs['frozen_'+name] = dict(path=record['path'],sha256=record['sha256'])
    _check_records(inputs)
    from vision.ball_profiles import load_enhanced
    profile = load_enhanced()
    summary = read_json(inputs['ball_summary']['path'])
    people = read_json(inputs['player_summary']['path'])
    source = Path(inputs['source']['path']).resolve()
    if (Path(summary['source']).resolve()!=source or Path(people['source']).resolve()!=source or
            summary.get('source_sha256')!=inputs['source']['sha256'] or
            people.get('source_sha256')!=inputs['source']['sha256'] or
            summary.get('source_start_frame')!=0 or summary.get('processed_frames')!=300 or
            summary.get('source_fps')!=25 or people.get('source_start_frame')!=0 or
            people.get('processed_frames')!=300 or people.get('source_fps')!=25 or people.get('stride')!=1):
        raise ValueError('Fixed source/player/ball cache window does not match protocol')
    if (Path(summary['cached_players_csv']).resolve()!=Path(inputs['players']['path']).resolve() or
            Path(summary['model']).resolve()!=profile['primary'] or
            Path(summary['fusion_model']).resolve()!=profile['fusion'] or
            Path(summary['additional_recovery']['model']).resolve()!=profile['auxiliary']):
        raise ValueError('Fixed upstream model/player cache recipe mismatch')
    models = {}
    for role in ('primary','fusion','auxiliary','classifier'):
        record = file_record(profile[role])
        inputs['model_'+role] = record
        if role != 'classifier':
            models[record['path']] = dict(record,role=role)
    for name in ('profile_file','patch_config'):
        inputs[name] = file_record(profile[name])
    # Bound before and after this run; no selector/filter implementation is edited.
    dependencies = ('vision/ball_tracking.py','vision/ball_fusion.py','vision/ball_additional_recovery.py',
                    'vision/ball_quality.py','vision/airborne_recovery.py','vision/ball_patch_recovery.py',
                    'vision/validation.py','project_paths.py')
    for name in dependencies:
        inputs['policy_'+name] = file_record(ROOT/name)
    _check_records(inputs)
    return dict(output=output, inputs=inputs, models=models, profile=profile, fixed=expected)


def compare_csv(baseline, actual):
    """Require byte identity and retain all row/field differences when not equal."""
    before, after = Path(baseline).read_bytes(), Path(actual).read_bytes()
    with Path(baseline).open(encoding='utf-8-sig',newline='') as handle:
        a = csv.DictReader(handle); fields_a, rows_a = a.fieldnames, list(a)
    with Path(actual).open(encoding='utf-8-sig',newline='') as handle:
        b = csv.DictReader(handle); fields_b, rows_b = b.fieldnames, list(b)
    changes = []
    for index in range(max(len(rows_a),len(rows_b))):
        left = rows_a[index] if index<len(rows_a) else None
        right = rows_b[index] if index<len(rows_b) else None
        if left != right:
            changes.append(dict(row_index=index,source_frame=(left or right or {}).get('source_frame'),
                                before=left,after=right))
    return dict(byte_identical=before==after, fields_identical=fields_a==fields_b,
                baseline_rows=len(rows_a), actual_rows=len(rows_b), changed_rows=changes,
                baseline=file_record(baseline), actual=file_record(actual))


def _prepare_runtime():
    runtime = ROOT/'outputs/ball_training/cuda_packages'
    if (runtime/'torch/__init__.py').is_file() and 'torch' not in sys.modules:
        sys.path.insert(0,str(runtime))
    os.environ.setdefault('YOLO_AUTOINSTALL','false')
    return runtime


def run(output):
    """Measure the declared old081 recipe under detached observation, without GT."""
    state = _preflight(output)
    inputs, profile, out = state['inputs'], state['profile'], state['output']
    index = build_frame_index(inputs['source']['path'],0,300,
        expected_source_sha256=inputs['source']['sha256'],expected_fps=25)
    _check_records(inputs)
    runtime = _prepare_runtime()
    from vision import track_ball
    import torch
    import ultralytics
    out.mkdir(parents=True,exist_ok=False)
    capture = DetectCapture(track_ball,index,state['models'])
    started = time.perf_counter()
    receipt = dict(schema='detached_candidate_flow_receipt027',started_at=datetime.now(timezone.utc).isoformat(),
        status='running',source_id='sngs081',source_role='exposed diagnostic source, not a new holdout',
        inputs=inputs,fixed_parameters=state['fixed'],models=state['models'],
        protocol_scope_correction_applied=True, ground_truth_coordinates_loaded=False,
        neural_selection_or_filter_policy_changed=False,source_frame_index=index.metadata,
        runtime=dict(python=sys.version,torch=torch.__version__,torch_path=torch.__file__,
                     ultralytics=ultralytics.__version__,ultralytics_path=ultralytics.__file__,
                     cuda_available=torch.cuda.is_available(),cuda_build=torch.version.cuda,
                     cuda_override_path=str(runtime)),
        raw_candidate_scope='Model predict outputs at existing conf=.05 after backend suppression, before host filters; not unsuppressed logits.',
        exact_temporal_rejection_reasons_available=False,
        host_filter_rejection_scope='Raw versus returned pool membership only; no individual color/geometry gate reason is inferred. Optional unrequested pools are explicitly marked.',
        limits=['Telemetry is diagnostic only and creates no recovery policy or accuracy gain.',
                'Audit work adds decoding/hash/serialization overhead; this is not a full pipeline speed benchmark.',
                'Ball/person references are never parsed by this CLI; original baseline CSV is compared only after inference.'])
    write_json(out/'receipt.json',receipt)
    try:
        with capture:
            track_ball.run(video=Path(inputs['source']['path']), output=out/'ball',
                model=profile['primary'],max_frames=300,players_csv=Path(inputs['players']['path']),
                search='association_verified',start_frame=0,ball_class=0,imgsz=960,
                recover_closeups=True,fusion_model=profile['fusion'],fusion_policy='demand',
                quality_recovery=True,quality_mode='edge',patch_config=profile['patch_config'],
                auxiliary_model=profile['auxiliary'])
        _check_records(inputs)
        primary = [c for c in capture.calls if c['model']['role']=='primary']
        if (set(c['source_frame'] for c in primary)!=set(range(300)) or
                Counter((c['source_frame'],c['imgsz']) for c in primary)!=Counter((n,s) for n in range(300) for s in (960,1280)) or
                any(not c['succeeded'] for c in capture.calls)):
            raise ValueError('Audit did not capture exactly both original primary scales on all300frames')
        comparison = compare_csv(inputs['baseline_csv']['path'],out/'ball/ball_tracks.csv')
        write_json(out/'baseline_comparison.json',comparison)
        receipt['baseline_comparison'] = file_record(out/'baseline_comparison.json')
        if not comparison['byte_identical'] or comparison['baseline_rows']!=300 or comparison['actual_rows']!=300:
            raise ValueError('Audit inference changed the frozen baseline CSV; differences were preserved')
        receipt['status']='verified_observation_only'
    except BaseException as error:
        receipt['status']='failed_preserved'
        receipt['error']=dict(type=type(error).__name__,message=str(error))
        raise
    finally:
        write_json(out/'source_frame_index.json',dict(metadata=index.metadata,frames=index.records))
        write_json(out/'detector_calls.json',dict(schema='actual_detector_call_flow027',calls=capture.calls,
                   model_inventory=state['models'],verification_errors=capture.verification_errors))
        receipt['completed_at']=datetime.now(timezone.utc).isoformat()
        receipt['audit_wall_seconds']=round(time.perf_counter()-started,6)
        receipt['captured_calls']=len(capture.calls)
        receipt['call_counts_by_role']=dict(Counter(c['model']['role'] for c in capture.calls))
        receipt['deferred_call_count']=sum(c['deferred_history'] for c in capture.calls)
        receipt['artifacts']={name:file_record(out/name) for name in
            ('source_frame_index.json','detector_calls.json')}
        if (out/'ball/ball_tracks.csv').is_file():
            receipt['artifacts']['ball_tracks.csv']=file_record(out/'ball/ball_tracks.csv')
        receipt['detect_callable_restored']=track_ball.detect is capture._original
        write_json(out/'receipt.json',receipt)
    return receipt


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case081',action='store_true',required=True,
                        help='Use the predeclared fixed exposed081 source/models/window')
    parser.add_argument('--output',type=Path,required=True,help='New output folder; failed runs are retained')
    args=parser.parse_args(argv)
    try:
        result=run(args.output)
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.error(str(error))
    print(json.dumps(dict(status=result['status'],captured_calls=result['captured_calls'],
                         counts_by_role=result['call_counts_by_role'],output=str(args.output.resolve()))))
    return result


if __name__=='__main__':
    main()
