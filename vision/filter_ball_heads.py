"""Opt-in phase-026 postprocessing of existing source-bound ball/person caches.

No ball/person tracking is rerun and no ball coordinates are created. Outputs
always use a new directory. Historical inference timing is not pipeline speed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from project_paths import PROJECT_ROOT, DEFAULT_MODEL
from vision.head_attachment import HeadAttachmentFilter
from vision.head_pose_guard import HeadPoseGuard, POSE_MODEL_SHA256

POSE_MODEL_PATH = PROJECT_ROOT / 'models/pose/yolo11n-pose.pt'
FINAL_FREEZE_PATH = PROJECT_ROOT / 'outputs/vision/ball_head_026/candidate_v2/final_freeze.json'
FINAL_FREEZE_SHA256 = '3d1ddbb74bbeefdd968bb66469e1a6f06d515cf86f5a4c9413780fcce9162acb'
OBSERVER_CODE_SHA256 = 'a27f5a79ab920a2f9175401819a9d1cd4f0fb5c4c25c34bf89f0244f8726d1b7'
PARAMETERS = dict(imgsz=640, conf=.25, verbose=False, save=False)
PROFILE = 'accepted_research026_current_pose_cache_postprocess'


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _record(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path))


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f'Invalid {name}')
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f'Invalid {name}') from error
    if not math.isfinite(number):
        raise ValueError(f'Invalid {name}')
    return number


def _integer(value, name):
    number = _finite(value, name)
    if number < 0 or not number.is_integer():
        raise ValueError(f'Invalid {name}')
    return int(number)


def _same_number(value, expected):
    return math.isclose(_finite(value, 'numeric binding'), expected, rel_tol=0, abs_tol=1e-6)


def _prepare_runtime():
    # Match process_replay: select the local CUDA build before importing torch.
    runtime = PROJECT_ROOT / 'outputs/ball_training/cuda_packages'
    if (runtime / 'torch/__init__.py').is_file() and 'torch' not in sys.modules:
        sys.path.insert(0, str(runtime))
    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
    return runtime


def _check_freeze():
    if digest(FINAL_FREEZE_PATH) != FINAL_FREEZE_SHA256:
        raise ValueError('Frozen phase-026 candidate manifest SHA256 mismatch')
    frozen = _json(FINAL_FREEZE_PATH)
    if json.loads(json.dumps(HeadPoseGuard.profile())) != frozen['profile']:
        raise ValueError('Frozen phase-026 guard implementation/profile changed')
    return _record(FINAL_FREEZE_PATH)


def _rows(path, required):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)) or not set(required) <= set(fields):
            raise ValueError(f'Missing or duplicate CSV fields in {path}')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'Malformed CSV row in {path}')
    return fields, rows


def _preflight(players_csv, ball_csv):
    inputs = {name: _record(path) for name, path in dict(
        players_csv=players_csv, ball_csv=ball_csv,
        players_summary=players_csv.with_name('summary.json'),
        ball_summary=ball_csv.with_name('summary.json')).items()}
    people = _json(inputs['players_summary']['path'])
    ball = _json(inputs['ball_summary']['path'])
    if ball.get('postprocess', {}).get('profile_name') == PROFILE:
        raise ValueError('This ball cache already has the phase-026 postprocessor')
    start = _integer(ball.get('source_start_frame'), 'source_start_frame')
    count = _integer(ball.get('processed_frames'), 'processed_frames')
    fps = _finite(ball.get('source_fps'), 'source_fps')
    if count < 1 or fps <= 0:
        raise ValueError('Invalid source window/FPS')
    source = Path(ball['source']).resolve()
    source_record = _record(source)
    for summary in (people, ball):
        if (type(summary.get('source_start_frame')) is not int or
                type(summary.get('processed_frames')) is not int or
                type(summary.get('source_fps')) not in (int, float)):
            raise ValueError('Source window/FPS metadata must use numeric JSON values')
        if (Path(summary['source']).resolve() != source or
                summary.get('source_sha256') != source_record['sha256'] or
                _integer(summary.get('source_start_frame'), 'source_start_frame') != start or
                _integer(summary.get('processed_frames'), 'processed_frames') != count or
                not _same_number(summary.get('source_fps'), fps)):
            raise ValueError('Player/ball source, hash, window or FPS mismatch')
    if people.get('stride') != 1 or isinstance(people.get('stride'), bool):
        raise ValueError('Person cache stride must be one current source frame')
    if ball.get('stride', 1) != 1 or isinstance(ball.get('stride', 1), bool):
        raise ValueError('Ball cache stride must be one current source frame')
    if not ball.get('cached_players_csv') or Path(ball['cached_players_csv']).resolve() != players_csv:
        raise ValueError('Ball summary cached player CSV binding mismatch')
    for summary, key, expected in ((people, 'tracks_sha256', inputs['players_csv']['sha256']),
                                   (people, 'csv_sha256', inputs['players_csv']['sha256']),
                                   (ball, 'ball_tracks_sha256', inputs['ball_csv']['sha256']),
                                   (ball, 'csv_sha256', inputs['ball_csv']['sha256']),
                                   (ball, 'cached_players_sha256', inputs['players_csv']['sha256'])):
        if key in summary and summary[key] != expected:
            raise ValueError(f'Upstream CSV hash binding mismatch: {key}')
    import cv2
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError('Cannot open original source video')
        width, height = (int(capture.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if (min(width, height) < 2 or
                not math.isclose(capture.get(cv2.CAP_PROP_FPS), fps, abs_tol=.001, rel_tol=0) or
                capture.get(cv2.CAP_PROP_FRAME_COUNT) < start + count):
            raise ValueError('Original source media geometry, FPS or window mismatch')
    finally:
        capture.release()
    fields, balls = _rows(ball_csv, ('source_frame', 'time_seconds', 'state', 'x', 'y'))
    _, persons = _rows(players_csv, ('source_frame', 'time_seconds', 'track_id', 'x1', 'y1', 'x2', 'y2'))
    if {'head_filter_applied','head_filter_reason'} & set(fields):
        raise ValueError('Input CSV already contains head-filter metadata')
    if len(balls) != count:
        raise ValueError('Ball cache must contain one row per consecutive source frame')
    numeric_balls, groups = {}, defaultdict(list)
    for offset, row in enumerate(balls):
        frame = _integer(row['source_frame'], 'ball source_frame')
        if frame != start + offset or not _same_number(row['time_seconds'], frame / fps):
            raise ValueError('Ball frames must be consecutive with original-source timestamps')
        if row['state'] not in ('observed', 'unknown', 'pending'):
            raise ValueError('Invalid ball state')
        observation = dict(row)
        if row['state'] == 'observed':
            for key, maximum in (('x', width), ('y', height)):
                observation[key] = _finite(row[key], f'ball {key}')
                if not 0 <= observation[key] <= maximum:
                    raise ValueError('Observed ball point outside source frame')
            if row.get('confidence', '') != '':
                observation['confidence'] = _finite(row['confidence'], 'ball confidence')
        else:
            observation.update(x=None, y=None)
        if 'bbox' in row:
            observation['bbox'] = json.loads(row['bbox']) if row['bbox'] else None
        numeric_balls[frame] = observation
    previous_frame = None
    for row in persons:
        frame = _integer(row['source_frame'], 'person source_frame')
        if (not start <= frame < start + count or (previous_frame is not None and frame < previous_frame)
                or not _same_number(row['time_seconds'], frame / fps)):
            raise ValueError('Person rows must be current, ordered and inside the source window')
        previous_frame = frame
        person = dict(row)
        for key in ('x1', 'y1', 'x2', 'y2'):
            person[key] = _finite(row[key], f'person {key}')
        if not (0 <= person['x1'] < person['x2'] <= width and 0 <= person['y1'] < person['y2'] <= height):
            raise ValueError('Invalid current person bbox geometry')
        groups[frame].append(person)
    cuts = set()
    for summary in (people, ball):
        for value in summary.get('scene_cuts', []):
            cut = _integer(value, 'scene cut')
            if not start <= cut < start + count:
                raise ValueError('Scene cut outside source window')
            cuts.add(cut)
    return dict(inputs=inputs, people=people, ball=ball, source=source_record,
                start=start, count=count, fps=fps, width=width, height=height,
                fields=fields, raw_balls=balls, balls=numeric_balls, players=groups, cuts=cuts)


def _crop(frame, bbox):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    pw, ph = x2-x1, y2-y1
    roi = [max(0, math.floor(x1-.1*pw)), max(0, math.floor(y1-.1*ph)),
           min(width, math.ceil(x2+.1*pw)), min(height, math.ceil(y2+.1*ph))]
    left, top, right, bottom = roi
    crop = frame[top:bottom, left:right].copy()
    if crop.size == 0:
        raise ValueError('Empty current person crop')
    return roi, crop


def _array_digest(array):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _decode(capture, source_frame, fps):
    import cv2
    capture.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
    before = capture.get(cv2.CAP_PROP_POS_FRAMES)
    ok, frame = capture.read()
    after = capture.get(cv2.CAP_PROP_POS_FRAMES)
    if (not ok or not math.isclose(before, source_frame, abs_tol=1e-6, rel_tol=0) or
            not math.isclose(after, source_frame+1, abs_tol=1e-6, rel_tol=0) or
            not math.isclose(capture.get(cv2.CAP_PROP_FPS), fps, abs_tol=.001, rel_tol=0)):
        raise ValueError(f'Cannot decode exact current source frame {source_frame}')
    return frame


class _LiveObserver:
    def __init__(self):
        runtime = _prepare_runtime()
        import torch
        import ultralytics
        from ultralytics import YOLO
        self.torch = torch
        self.model = YOLO(str(POSE_MODEL_PATH), task='pose')
        self.device = 0 if torch.cuda.is_available() else 'cpu'
        self.runtime = dict(python=sys.version, torch=torch.__version__, torch_path=torch.__file__,
                            ultralytics=ultralytics.__version__, ultralytics_path=ultralytics.__file__,
                            cuda_available=torch.cuda.is_available(), cuda_build=torch.version.cuda,
                            cuda_override_path=str(runtime))
        self.last = {}

    def __call__(self, frame, request):
        from vision.inference_runtime import inference_device
        import numpy as np
        roi, crop = _crop(frame, request['person_bbox'])
        left, top = roi[:2]
        started = time.perf_counter()
        result = self.model.predict(source=crop, device=self.device, **PARAMETERS)[0]
        if self.torch.cuda.is_available() and str(inference_device(self.model)).startswith('cuda'):
            self.torch.cuda.synchronize()
        poses = []
        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
        confidences = result.boxes.conf.cpu().numpy() if result.boxes is not None else []
        points = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else []
        point_conf = (result.keypoints.conf.cpu().numpy()
                      if result.keypoints is not None and result.keypoints.conf is not None
                      else np.zeros((len(boxes), 17)))
        for box, confidence, xy, conf in zip(boxes, confidences, points, point_conf):
            poses.append(dict(bbox=(box.astype(float)+[left, top, left, top]).tolist(),
                              confidence=float(confidence),
                              keypoints_xy=(xy.astype(float)+[left, top]).tolist(),
                              keypoints_conf=conf.tolist()))
        backend = getattr(getattr(self.model, 'predictor', None), 'model', None)
        self.last = dict(inference_device_observer=inference_device(self.model),
                         predictor_backend_device=str(getattr(backend, 'device', 'unreported')),
                         predictor_backend_class=f'{type(backend).__module__}.{type(backend).__name__}',
                         predictor_backend_fp16=bool(getattr(backend, 'fp16', False)),
                         inference_wall_ms=(time.perf_counter()-started)*1000,
                         ultralytics_speed_ms=result.speed)
        return dict(source_frame=request['source_frame'], track_id=request['track_id'],
                    model_sha256=POSE_MODEL_SHA256, poses=poses)


def _request(data, frame, track, person):
    point = data['balls'][frame]
    return dict(id=f'current_{frame:09d}', source=data['source']['path'],
                source_sha256=data['source']['sha256'], source_frame=frame, fps=data['fps'],
                track_id=track, person_bbox=[person[k] for k in ('x1','y1','x2','y2')],
                selected_ball={key: point.get(key) for key in ('state','x','y')},
                player_csv_sha256=data['inputs']['players_csv']['sha256'],
                ball_csv_sha256=data['inputs']['ball_csv']['sha256'])


def _current_case(case, data):
    frame = case.get('source_frame')
    if type(frame) is not int or frame not in data['balls']:
        raise ValueError('Pose cache source frame outside current ball window')
    track = case.get('track_id')
    matches = [row for row in data['players'].get(frame, []) if row['track_id'] == track and track]
    if len(matches) != 1:
        raise ValueError('Pose cache lacks a unique current person track')
    expected = _request(data, frame, track, matches[0])
    for key in ('source_sha256','source_frame','fps','track_id','person_bbox','selected_ball',
                'player_csv_sha256','ball_csv_sha256'):
        if case.get(key) != expected[key]:
            raise ValueError(f'Pose cache current-row binding mismatch: {key}')
    if Path(case['source']).resolve() != Path(data['source']['path']):
        raise ValueError('Pose cache source path mismatch')
    return expected


def _cache(path, data, require_production):
    path = Path(path).resolve()
    report = _json(path)
    if report.get('schema') != 'current_pose_feasibility_observations026':
        raise ValueError('Unsupported pose cache schema')
    production = report.get('production_measurements', True)
    if type(production) is not bool or (require_production and not production):
        raise ValueError('Production CLI cannot use injected pose measurements')
    if (report.get('model_sha256') != POSE_MODEL_SHA256 or
            report.get('crop_padding_fraction_of_bbox') != .1 or
            any(report.get('prediction_parameters', {}).get(k) != v for k, v in PARAMETERS.items())):
        raise ValueError('Pose cache model or inference parameters mismatch')
    bindings = dict(pose_cache=_record(path))
    code = Path(report['code_path']).resolve()
    expected_code = digest(__file__) if code == Path(__file__).resolve() else OBSERVER_CODE_SHA256
    if digest(code) != report.get('code_sha256') or report['code_sha256'] != expected_code:
        raise ValueError('Pose cache observer code SHA256 mismatch')
    if production and Path(report['model_path']).resolve() != POSE_MODEL_PATH.resolve():
        raise ValueError('Pose cache checkpoint path mismatch')
    if production and digest(report['model_path']) != POSE_MODEL_SHA256:
        raise ValueError('Pose cache checkpoint file SHA256 mismatch')
    request_path = Path(report['request_path']).resolve()
    if digest(request_path) != report.get('request_sha256'):
        raise ValueError('Pose cache request SHA256 mismatch')
    bindings.update(pose_cache_code=_record(code), pose_cache_request=_record(request_path))
    request = _json(request_path)
    if (request.get('crop_padding_fraction_of_bbox') != .1 or request.get('imgsz') != 640 or
            request.get('box_confidence') != .25 or request.get('frame_base', 0) != 0):
        raise ValueError('Pose cache request parameters mismatch')
    requested = {}
    for case in request.get('cases', []):
        if Path(case['source']).resolve() != Path(data['source']['path']):
            continue
        current = _current_case(case, data)
        key = (current['source_frame'], current['track_id'])
        if key in requested:
            raise ValueError('Duplicate current pose request')
        requested[key] = case
    source_hashes = {str(Path(key).resolve()): value for key, value in report.get('source_sha256', {}).items()}
    if source_hashes.get(data['source']['path']) != data['source']['sha256']:
        raise ValueError('Pose cache source SHA256 mapping mismatch')
    observations = {}
    for observation in report.get('observations', []):
        if Path(observation['source_path']).resolve() != Path(data['source']['path']):
            continue  # A shared cache may contain measurements for other videos.
        case = observation['case']
        current = _current_case(case, data)
        key = (current['source_frame'], current['track_id'])
        if key in observations or requested.get(key) != case:
            raise ValueError('Duplicate pose observation or request/case mismatch')
        if (observation.get('source_sha256') != data['source']['sha256'] or
                observation.get('source_frame_base') != 0 or
                observation.get('requested_person_bbox_global_xyxy') != current['person_bbox'] or
                not _same_number(observation.get('decoded_fps'), data['fps']) or
                not _same_number(observation.get('opencv_position_before_read'), key[0]) or
                not _same_number(observation.get('opencv_position_after_read'), key[0]+1)):
            raise ValueError('Pose observation source/frame/geometry binding mismatch')
        for name, record in observation.get('files', {}).items():
            if digest(record['path']) != record.get('sha256'):
                raise ValueError(f'Pose cache artifact file SHA256 mismatch: {name}')
            bindings[f'pose_artifact_{len(bindings)}'] = _record(record['path'])
        observations[key] = observation
    if set(observations) != set(requested):
        raise ValueError('Pose cache request/observation inventory mismatch')
    return report, observations, bindings, production


def _validate_pixels(observation, frame, request):
    roi, crop = _crop(frame, request['person_bbox'])
    if (observation.get('frame_shape_hw') != list(frame.shape[:2]) or
            observation.get('frame_bgr_sha256') != _array_digest(frame) or
            observation.get('roi_global_xyxy') != roi or
            observation.get('roi_shape_hw') != list(crop.shape[:2]) or
            observation.get('roi_bgr_sha256') != _array_digest(crop)):
        raise ValueError('Pose cache decoded current frame/crop SHA256 mismatch')


def _guard_record(observation, request):
    return dict(source_frame=request['source_frame'], track_id=request['track_id'],
                model_sha256=POSE_MODEL_SHA256,
                poses=[dict(bbox=instance['bbox_global_xyxy'], confidence=instance['box_confidence'],
                            keypoints_xy=instance['keypoints_global_xy'],
                            keypoints_conf=instance['keypoint_confidences'])
                       for instance in observation['instances']])


def _measurement(frame, request, record, details=None):
    if (not isinstance(record, dict) or record.get('source_frame') != request['source_frame'] or
            record.get('track_id') != request['track_id'] or record.get('model_sha256') != POSE_MODEL_SHA256):
        raise ValueError('Observer returned a stale frame, track or model binding')
    roi, crop = _crop(frame, request['person_bbox'])
    return dict(case=request, source_path=request['source'], source_sha256=request['source_sha256'],
                source_frame_base=0, opencv_position_before_read=request['source_frame'],
                opencv_position_after_read=request['source_frame']+1, decoded_fps=request['fps'],
                frame_shape_hw=list(frame.shape[:2]), frame_bgr_sha256=_array_digest(frame),
                requested_person_bbox_global_xyxy=request['person_bbox'], roi_global_xyxy=roi,
                roi_shape_hw=list(crop.shape[:2]), roi_bgr_sha256=_array_digest(crop),
                instances=[dict(bbox_global_xyxy=pose['bbox'], box_confidence=pose['confidence'],
                                keypoints_global_xy=pose['keypoints_xy'],
                                keypoint_confidences=pose['keypoints_conf']) for pose in record['poses']],
                **(details or {}))


def _unchanged(records):
    for record in records.values():
        if digest(record['path']) != record['sha256']:
            raise ValueError(f'Input changed during postprocessing: {record["path"]}')


def run(players_csv, ball_csv, output, *, pose_cache=None, observer=None,
        skip_context=False, context_builder=None, require_production=False):
    """Write an isolated cache; injected observers are marked nonproduction.

    ``observer(frame_bgr, request)`` supplies a guard-format current pose record.
    ``context_builder(players, new_ball, person_model, output_json)`` replaces
    only the context adapter in tests. The CLI always requires real measurements.
    """
    started = time.perf_counter()
    players_csv, ball_csv, output = (Path(path).resolve() for path in (players_csv, ball_csv, output))
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if pose_cache is not None and observer is not None:
        raise ValueError('Choose a pose cache or a live observer, not both')
    if require_production and observer is not None:
        raise ValueError('Production CLI cannot use an injected observer')
    freeze = _check_freeze()
    data = _preflight(players_csv, ball_csv)
    bindings = {**data['inputs'], 'source': data['source'], 'candidate_freeze': freeze,
                'postprocess_code': _record(__file__)}
    # Reuse the evaluator's complete model inventory, including phase-019
    # classifiers/configuration and auxiliary models, without importing torch.
    from vision.evaluate_control_review import _models
    upstream_models = _models(data['people'], data['ball'])
    for index, record in enumerate(upstream_models):
        bindings[f'upstream_model_{index}'] = record
    cache_report, cached, production = None, {}, observer is None
    if pose_cache is not None:
        cache_report, cached, cache_bindings, production = _cache(pose_cache, data, require_production)
        bindings.update(cache_bindings)
    if production or require_production:
        if digest(POSE_MODEL_PATH) != POSE_MODEL_SHA256:
            raise ValueError('Pinned pose checkpoint SHA256 mismatch')
        bindings['pose_checkpoint'] = _record(POSE_MODEL_PATH)
    person_model = Path(data['people'].get('model') or DEFAULT_MODEL.with_name('yolov8m.pt')).resolve()
    if not skip_context:
        model_record = _record(person_model)
        expected = data['people'].get('model_sha256')
        if expected and expected != model_record['sha256']:
            raise ValueError('Current person context model SHA256 mismatch')
        bindings['context_checkpoint'] = model_record
    import cv2
    capture = cv2.VideoCapture(data['source']['path'])
    probe, guard = HeadAttachmentFilter(data['fps']), HeadPoseGuard(data['fps'])
    rows, changes, diagnostics, requests, observations = [], [], [], [], []
    active_observer = observer
    try:
        for original in data['raw_balls']:
            n = int(original['source_frame'])
            observation, players = data['balls'][n], data['players'].get(n, [])
            probe.update(n, observation, players, cut=n in data['cuts'])
            current = probe.last
            pose_by_track = {}
            if current['consecutive_head_observations'] and current.get('track_id'):
                track = current['track_id']
                person = next(row for row in players if row['track_id'] == track)
                request = _request(data, n, track, person)
                frame = _decode(capture, n, data['fps'])
                if tuple(frame.shape[:2]) != (data['height'], data['width']):
                    raise ValueError('Decoded current frame geometry changed')
                if pose_cache is not None:
                    measured = cached.get((n, track))
                    if measured is None:
                        raise ValueError(f'Pose cache missing current head match frame {n}, track {track}')
                    _validate_pixels(measured, frame, request)
                    record = _guard_record(measured, request)
                    details = {k: measured[k] for k in ('inference_device_observer','predictor_backend_device',
                               'predictor_backend_class','predictor_backend_fp16','inference_wall_ms') if k in measured}
                else:
                    if active_observer is None:
                        active_observer = _LiveObserver()
                    record = active_observer(frame, deepcopy(request))
                    details = dict(getattr(active_observer, 'last', {}))
                measured = _measurement(frame, request, record, details)
                requests.append(request)
                observations.append(measured)
                pose_by_track[track] = record
            selected = guard.update(n, observation, players, pose_by_track, cut=n in data['cuts'])
            after = dict(original, head_filter_applied='0', head_filter_reason='')
            if guard.last['applied']:
                # No coordinate can be added or changed: clear the selected point only.
                after['state'] = selected['state']
                for key in ('x','y','confidence','bbox'):
                    if key in after:
                        if selected.get(key) is not None:
                            raise AssertionError('Frozen guard introduced coordinates')
                        after[key] = ''
                after.update(head_filter_applied='1',
                             head_filter_reason='persistent_anatomical_head_attachment_suspect')
                changes.append(dict(source_frame=n, before=dict(original), after=dict(after),
                                    guard=deepcopy(guard.last)))
            diagnostics.append(deepcopy(guard.last))
            rows.append(after)
    finally:
        capture.release()
    _unchanged(bindings)
    summary = deepcopy(data['ball'])
    historical = {key: summary.pop(key) for key in ('wall_seconds','processing_fps','timing') if key in summary}
    upstream_limits = summary.pop('limits', None)
    summary['upstream'] = dict(input_files=data['inputs'], historical_timing=historical,
                               limits=upstream_limits)
    counts = dict(Counter(row['state'] for row in rows))
    summary['state_counts'] = counts
    for state in ('observed','pending','unknown'):
        if state+'_frames' in summary:
            summary[state+'_frames'] = counts.get(state, 0)
    summary['cached_players_csv'] = str(players_csv)
    summary['cached_players_sha256'] = data['inputs']['players_csv']['sha256']
    auxiliary = list(summary.get('auxiliary_models') or [])
    if any(record.get('role') == 'head_pose_guard026' for record in auxiliary):
        raise ValueError('Upstream cache already records a phase-026 pose guard')
    auxiliary.append(dict(role='head_pose_guard026', model=str(POSE_MODEL_PATH.resolve()),
                          sha256=POSE_MODEL_SHA256))
    summary['auxiliary_models'] = auxiliary
    summary['postprocess'] = dict(profile_name=PROFILE, profile=HeadPoseGuard.profile(),
        production_measurements=production, measurement_mode='cached_current_pose' if pose_cache else
        ('live_current_pose' if production else 'injected_current_pose_nonproduction'),
        candidate_freeze=freeze, code=_record(__file__), input_files=data['inputs'],
        upstream_model_inventory=upstream_models,
        pose_model=dict(path=str(POSE_MODEL_PATH.resolve()), sha256=POSE_MODEL_SHA256),
        pose_cache=_record(pose_cache) if pose_cache else None,
        current_head_match_frames=[case['source_frame'] for case in requests],
        current_head_match_count=len(requests),
        withheld_frames=[change['source_frame'] for change in changes], withheld_count=len(changes),
        context_policy='explicitly_skipped' if skip_context else 'recomputed_from_retained_points',
        runtime=getattr(active_observer, 'runtime', None) if pose_cache is None else cache_report.get('runtime'),
        limits='Opt-in accepted research026 cache postprocessor. No new ball coordinates or identity/contact proof. '
               'Cached inference and rendering do not measure fresh full-pipeline neural-network speed.')
    summary['limits'] = summary['postprocess']['limits']
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.head026-', dir=output.parent)).resolve()
    if stage.parent != output.parent or not stage.name.startswith('.head026-'):
        raise AssertionError('Unsafe staging path')
    try:
        result_csv = stage / 'ball_tracks.csv'
        with result_csv.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=data['fields']+['head_filter_applied','head_filter_reason'])
            writer.writeheader()
            writer.writerows(rows)
        summary['ball_tracks_sha256'] = digest(result_csv)
        if 'csv_sha256' in summary:
            summary['csv_sha256'] = summary['ball_tracks_sha256']
        _write_json(stage / 'summary.json', summary)
        request_report = dict(schema='current_pose_observer_request026', frame_base=0,
            crop_padding_fraction_of_bbox=.1, imgsz=640, box_confidence=.25, cases=requests)
        _write_json(stage / 'pose_request.json', request_report)
        pose_report = dict(schema='current_pose_feasibility_observations026',
            production_measurements=production, request_path=str(output / 'pose_request.json'),
            request_sha256=digest(stage / 'pose_request.json'), code_path=str(Path(__file__).resolve()),
            code_sha256=digest(__file__), model_path=str(POSE_MODEL_PATH.resolve()), model_sha256=POSE_MODEL_SHA256,
            crop_padding_fraction_of_bbox=.1, prediction_parameters=dict(PARAMETERS),
            source_sha256={data['source']['path']: data['source']['sha256']}, observations=observations,
            runtime=summary['postprocess']['runtime'], upstream_pose_cache=_record(pose_cache) if pose_cache else None)
        _write_json(stage / 'pose_observations.json', pose_report)
        _write_json(stage / 'head_pose_audit.json', dict(schema='head_pose_guard026_cache_audit',
            source=data['source'], input_files=data['inputs'], production_measurements=production,
            changes=changes, frames=diagnostics))
        if not skip_context:
            _prepare_runtime()
            if context_builder is None:
                from vision.control_context import run as context_builder
            context_builder(players_csv, result_csv, person_model, stage / 'control_context.json')
            from vision.control_context import load_context
            load_context(stage / 'control_context.json', players_csv, result_csv, summary)
            if not (stage / 'control_context.json').is_file():
                raise ValueError('Context adapter did not create fresh context')
            summary['postprocess']['control_context'] = dict(path=str(output / 'control_context.json'),
                                                            sha256=digest(stage / 'control_context.json'))
        _unchanged(bindings)
        if output.exists():
            raise FileExistsError(f'Output appeared during postprocessing: {output}')
        summary['postprocess_wall_seconds'] = round(time.perf_counter()-started, 6)
        summary['postprocess']['completed_at'] = datetime.now(timezone.utc).isoformat()
        _write_json(stage / 'summary.json', summary)
        stage.rename(output)
    finally:
        if stage.exists():
            # This resolved staging path was checked above. It is always a child
            # of the requested output parent, never an input folder.
            shutil.rmtree(stage)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--players', type=Path, required=True)
    parser.add_argument('--ball', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pose-cache', type=Path, help='Reuse hash-bound current-frame pose observations')
    parser.add_argument('--skip-context', action='store_true', help='Explicitly omit recomputation of control context')
    args = parser.parse_args(argv)
    try:
        summary = run(args.players, args.ball, args.output, pose_cache=args.pose_cache,
                      skip_context=args.skip_context, require_production=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(dict(output=str(args.output.resolve()),
        withheld_frames=summary['postprocess']['withheld_frames'],
        current_head_match_count=len(summary['postprocess']['current_head_match_frames']),
        postprocess_wall_seconds=summary['postprocess_wall_seconds'])), flush=True)
    return summary


if __name__ == '__main__':
    main()
