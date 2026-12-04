"""Current-frame pose measurements only for the exposed phase-026 feasibility cases."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'outputs/ball_training/cuda_packages'
if (RUNTIME / 'torch/__init__.py').is_file() and 'torch' not in sys.modules:
    sys.path.insert(0, str(RUNTIME))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

import cv2
import numpy as np
import torch
import torchvision
import ultralytics
from ultralytics import YOLO
from vision.inference_runtime import inference_device

EXPECTED_MODEL_SHA256 = '869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0'
MODEL_URL = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-pose.pt'
NAMES = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
         'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
         'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
         'right_knee', 'left_ankle', 'right_ankle']
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
            (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
            (13, 15), (12, 14), (14, 16)]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0., x2 - x1) * max(0., y2 - y1)
    area1 = max(0., first[2] - first[0]) * max(0., first[3] - first[1])
    area2 = max(0., second[2] - second[0]) * max(0., second[3] - second[1])
    union = area1 + area2 - intersection
    return intersection / union if union else 0.


def save_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Cannot save {path}')
    return file_sha256(path)


def draw_observation(image, instances, requested_box, selected_ball, origin=(0, 0)):
    canvas = image.copy()
    offset = np.asarray(origin, dtype=float)
    box = np.asarray(requested_box, dtype=float).reshape(2, 2) - offset
    cv2.rectangle(canvas, tuple(np.rint(box[0]).astype(int)),
                  tuple(np.rint(box[1]).astype(int)), (255, 255, 0), 1)
    if selected_ball.get('x') is not None and selected_ball.get('y') is not None:
        center = np.rint(np.asarray([selected_ball['x'], selected_ball['y']]) - offset).astype(int)
        cv2.drawMarker(canvas, tuple(center), (0, 255, 255), cv2.MARKER_CROSS, 11, 1)
    for instance in instances:
        points = np.asarray(instance['keypoints_global_xy'], dtype=float) - offset
        confs = np.asarray(instance['keypoint_confidences'], dtype=float)
        pose_box = np.asarray(instance['bbox_global_xyxy']).reshape(2, 2) - offset
        cv2.rectangle(canvas, tuple(np.rint(pose_box[0]).astype(int)),
                      tuple(np.rint(pose_box[1]).astype(int)), (180, 180, 180), 1)
        for a, b in SKELETON:
            if confs[a] >= .25 and confs[b] >= .25:
                cv2.line(canvas, tuple(np.rint(points[a]).astype(int)),
                         tuple(np.rint(points[b]).astype(int)), (120, 160, 120), 1)
        for k, point in enumerate(points):
            if confs[k] < .25:
                continue
            color = (0, 0, 255) if k in (9, 10) else ((0, 255, 0) if k < 5 else (255, 150, 100))
            p = tuple(np.rint(point).astype(int))
            cv2.circle(canvas, p, 2, color, -1)
            if k < 5 or k in (7, 8, 9, 10):
                cv2.putText(canvas, str(k), (p[0] + 3, p[1]), cv2.FONT_HERSHEY_SIMPLEX, .3, color, 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'outputs/vision/ball_head_026/pose_feasibility_request.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/vision/ball_head_026/pose_pilot_cache')
    args = parser.parse_args()
    expected_root = (ROOT / 'outputs/vision/ball_head_026').resolve()
    if not args.output.resolve().is_relative_to(expected_root) or args.output.resolve() == expected_root:
        parser.error('Use a fresh output directory inside the separate phase-026 experiment')
    if args.output.exists():
        parser.error('Output already exists; refusing to overwrite earlier measurements')
    request = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    if request.get('no_veto_or_label_scoring') is not True:
        parser.error('Manifest must explicitly specify measurement-only operation')
    checkpoint = ROOT / 'models/pose/yolo11n-pose.pt'
    model_sha = file_sha256(checkpoint)
    if model_sha != EXPECTED_MODEL_SHA256:
        raise ValueError('Pinned model SHA256 mismatch')
    source_hashes = {}
    for case in request['cases']:
        source = Path(case['source']).resolve()
        if str(source) not in source_hashes:
            source_hashes[str(source)] = file_sha256(source)
        if source_hashes[str(source)] != case['source_sha256']:
            raise ValueError(f"Source SHA256 mismatch for {case['id']}")
    args.output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(checkpoint), task='pose')
    parameters = dict(imgsz=640, conf=.25, device=0, verbose=False, save=False)
    observations = []
    rows = []
    for case in request['cases']:
        source = Path(case['source']).resolve()
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise ValueError(f'Cannot open {source}')
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(case['source_frame']))
        before_read = float(capture.get(cv2.CAP_PROP_POS_FRAMES))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        ok, frame = capture.read()
        after_read = float(capture.get(cv2.CAP_PROP_POS_FRAMES))
        capture.release()
        if not ok:
            raise ValueError(f"Could not decode current frame {case['id']}")
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = map(float, case['person_bbox'])
        pw, ph = x2 - x1, y2 - y1
        roi_box = [max(0, math.floor(x1 - .1 * pw)), max(0, math.floor(y1 - .1 * ph)),
                   min(width, math.ceil(x2 + .1 * pw)), min(height, math.ceil(y2 + .1 * ph))]
        rx1, ry1, rx2, ry2 = roi_box
        crop = frame[ry1:ry2, rx1:rx2].copy()
        if crop.size == 0:
            raise ValueError(f"Empty crop {case['id']}")
        started = time.perf_counter()
        result = model.predict(source=crop, **parameters)[0]
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - started) * 1000
        instances = []
        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.zeros((0, 4))
        box_confs = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.zeros((0,))
        points = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else np.zeros((0, 17, 2))
        confs = result.keypoints.conf.cpu().numpy() if result.keypoints is not None and result.keypoints.conf is not None else np.zeros((len(boxes), 17))
        for index, (box, box_conf, xy, confidences) in enumerate(zip(boxes, box_confs, points, confs)):
            global_box = box.astype(float) + np.asarray([rx1, ry1, rx1, ry1])
            global_xy = xy.astype(float) + np.asarray([rx1, ry1])
            center = case['selected_ball']
            distances = None
            if center.get('x') is not None and center.get('y') is not None:
                distances = np.linalg.norm(global_xy - np.asarray([center['x'], center['y']]), axis=1).tolist()
            instances.append(dict(instance_index=index, bbox_crop_xyxy=box.tolist(),
                                  bbox_global_xyxy=global_box.tolist(), box_confidence=float(box_conf),
                                  iou_with_requested_person=iou(global_box, case['person_bbox']),
                                  keypoints_global_xy=global_xy.tolist(),
                                  keypoint_confidences=confidences.tolist(),
                                  selected_point_to_keypoint_distance_px=distances))
        ranked = sorted(instances, key=lambda value: value['iou_with_requested_person'], reverse=True)
        matches = [value['instance_index'] for value in instances if value['iou_with_requested_person'] >= .5]
        best = ranked[0] if ranked else None
        matched = instances[matches[0]] if len(matches) == 1 else None
        backend = getattr(model.predictor, 'model', None)
        annotated = draw_observation(frame, instances, case['person_bbox'], case['selected_ball'])
        annotated_crop = draw_observation(crop, instances, case['person_bbox'], case['selected_ball'], (rx1, ry1))
        legend = np.zeros((max(350, crop.shape[0]), crop.shape[1] + 440, 3), dtype=np.uint8)
        legend[:crop.shape[0], :crop.shape[1]] = annotated_crop
        lines = [case['id'], 'Native crop; all pose instances; no veto',
                 'cyan=person gray=pose yellow=selected point', 'green=face red=wrist; drawn conf >= .25']
        if best:
            lines.append(f"Best instance {best['instance_index']}: IoU={best['iou_with_requested_person']:.4f}")
            lines.extend(f"{i:02d} {name}: ({best['keypoints_global_xy'][i][0]:.2f},{best['keypoints_global_xy'][i][1]:.2f}) c={best['keypoint_confidences'][i]:.3f}" for i, name in enumerate(NAMES))
        else:
            lines.append('No pose instance detected')
        for line_index, line in enumerate(lines):
            cv2.putText(legend, line, (crop.shape[1] + 8, 15 + line_index * 15), cv2.FONT_HERSHEY_SIMPLEX, .34, (240, 240, 240), 1, cv2.LINE_AA)
        identifier = case['id']
        files = {}
        for suffix, value in [('current_frame.png', frame), ('native_crop.png', crop),
                              ('pose_overlay.png', annotated), ('pose_crop_overlay.png', legend)]:
            path = args.output / f'{identifier}_{suffix}'
            files[suffix] = dict(path=str(path), sha256=save_png(path, value))
        observation = dict(case=case, source_path=str(source), source_sha256=source_hashes[str(source)],
                           source_frame_base=0, opencv_position_before_read=before_read,
                           opencv_position_after_read=after_read, decoded_fps=fps,
                           frame_shape_hw=[height, width], frame_bgr_sha256=array_sha256(frame),
                           requested_person_bbox_global_xyxy=case['person_bbox'],
                           roi_global_xyxy=roi_box, roi_shape_hw=list(crop.shape[:2]),
                           roi_bgr_sha256=array_sha256(crop), native_crop_png_sha256=files['native_crop.png']['sha256'],
                           instances=instances, indices_with_iou_ge_0_5=matches,
                           unique_target_index_at_iou_0_5=matches[0] if len(matches) == 1 else None,
                           best_iou=best['iou_with_requested_person'] if best else None,
                           best_iou_margin_diagnostic_only=(ranked[0]['iou_with_requested_person'] - ranked[1]['iou_with_requested_person']) if len(ranked) > 1 else None,
                           inference_device_observer=inference_device(model),
                           predictor_backend_device=str(getattr(backend, 'device', 'unreported')),
                           predictor_backend_class=f'{type(backend).__module__}.{type(backend).__name__}',
                           predictor_backend_fp16=bool(getattr(backend, 'fp16', False)),
                           inference_wall_ms=wall_ms, ultralytics_speed_ms=result.speed,
                           files=files, no_veto_or_label_scoring=True)
        observations.append(observation)
        (args.output / f'{identifier}.json').write_text(json.dumps(observation, indent=2, allow_nan=False), encoding='utf-8')
        row = dict(case_id=identifier, frame=case['source_frame'], instance_count=len(instances),
                   unique_iou_match_count=len(matches), best_iou=observation['best_iou'],
                   predictor_backend_device=observation['predictor_backend_device'],
                   roi_width=crop.shape[1], roi_height=crop.shape[0], inference_wall_ms=wall_ms)
        for index in [0, 1, 2, 3, 4, 7, 8, 9, 10]:
            row[f'{NAMES[index]}_conf'] = matched['keypoint_confidences'][index] if matched else None
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = dict(schema='current_pose_feasibility_observations026', no_veto_or_label_scoring=True,
                  request_path=str(args.manifest.resolve()), request_sha256=file_sha256(args.manifest),
                  code_path=str(Path(__file__).resolve()), code_sha256=file_sha256(__file__),
                  model_path=str(checkpoint), model_url=MODEL_URL, model_sha256=model_sha,
                  model_bytes=checkpoint.stat().st_size, keypoint_names=NAMES,
                  crop_padding_fraction_of_bbox=.1, prediction_parameters=parameters,
                  frame_indexing='Zero-based OpenCV source_frame; no conversion',
                  annotation_confidence_threshold_display_only=.25,
                  runtime=dict(python=sys.version, torch=torch.__version__, torch_path=torch.__file__,
                               torchvision=torchvision.__version__, torchvision_path=torchvision.__file__,
                               ultralytics=ultralytics.__version__, ultralytics_path=ultralytics.__file__,
                               cuda_available=torch.cuda.is_available(), cuda_build=torch.version.cuda,
                               cuda_device_name=torch.cuda.get_device_name(0), cuda_override_path=str(RUNTIME)),
                  source_sha256=source_hashes, inherited_csv_hashes_not_recomputed=True,
                  observations=observations)
    (args.output / 'observations.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    with (args.output / 'availability.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Completed {len(observations)} current-frame pose observations in {args.output}', flush=True)


if __name__ == '__main__':
    main()
