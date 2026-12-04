"""Compare full-frame ball tracking with a causal, higher-resolution crop."""
import math
import time

from . import run_continuous_001 as bench
from .run_grass_filter_001 import load_data
from .run_tracking_gate_audit import BATCHES, WEIGHTS_RUN
from vision.ball_tracking import BallTrack, center, outside_people, valid_ball

WORK = bench.pilot.WORK
OUT = WORK / 'local_search_001'
HOLDOUT = 'local_search_holdout_001'
CROP_SIDE = 384
CROP_SIZE = 640
CROP_CONF = .20
MODES = ('full_frame', 'local_search')
cv2 = bench.cv2


def candidates(image, detections, people):
    return [{'bbox': box, 'confidence': confidence} for box, confidence in detections
            if valid_ball(image, box) and outside_people(box, people)]


def crop_region(image, point):
    height, width = image.shape[:2]
    side = min(CROP_SIDE, height, width)
    x = min(max(0, int(point[0]) - side // 2), width - side)
    y = min(max(0, int(point[1]) - side // 2), height - side)
    return image[y:y+side, x:x+side], x, y


def detect_crop(model, image, point, transform=None):
    crop, x, y = crop_region(image, point)
    detector_input = transform(crop) if transform else crop
    return [([left+x, top+y, right+x, bottom+y], confidence)
            for (left, top, right, bottom), confidence
            in bench.detect(model, detector_input, 0, CROP_SIZE, CROP_CONF)]


def search_region(tracker, anchor, number, full):
    """Choose a crop from an earlier confirmed full-frame detection."""
    if anchor is None:
        return None, None
    point, anchor_frame = anchor
    gap = number - anchor_frame
    strongest = max(full, key=lambda item: item['confidence'], default=None)
    full_recovery = (strongest is not None and strongest['confidence'] >= .35
                     and tracker.last_position is not None
                     and math.dist(center(strongest['bbox']), tracker.last_position)
                     > tracker.max_step * 2)
    if gap > tracker.max_gap or full_recovery:
        return None, None
    radius = tracker.max_step * min(gap, 2)
    nearby_full = any(item['confidence'] >= tracker.minimum_confidence
                      and math.dist(center(item['bbox']), point) <= radius for item in full)
    return anchor, None if nearby_full else (point, radius)


def update_with_crop(tracker, number, full, image, people, model, region, transform):
    raw, accepted = [], []
    if region is not None:
        point, radius = region
        raw = detect_crop(model, image, point, transform)
        nearby = [(box, conf) for box, conf in raw if math.dist(center(box), point) <= radius]
        accepted = candidates(image, nearby, people)
    return tracker.update(number, full + accepted, global_search=True), raw, accepted


def search_row(number, incremental_ms, truth, obs, raw, accepted):
    return {'source_frame': number, 'incremental_ms': incremental_ms,
            'raw_count': len(raw), 'accepted_count': len(accepted),
            'raw_within_20px': bool(truth and any(
                math.dist(center(box), truth) <= 20 for box, _ in raw)),
            'accepted_within_20px': bool(truth and any(
                math.dist(center(item['bbox']), truth) <= 20 for item in accepted)),
            'emitted_crop': any(obs['bbox'] is item['bbox'] for item in accepted)}


def frame_row(obs, frame, truth, top, ball_ms, people_ms, scene_ms):
    point = (obs['x'], obs['y']) if obs['state'] == 'observed' else None
    return {**obs, 'source_frame': frame['source_frame'], 'visibility': frame['visibility'],
            'error_px': math.dist(point, truth) if point and truth else None,
            'raw_box': top[0] if top else None,
            'raw_error_px': math.dist(center(top[0]), truth) if top and truth else None,
            'ball_ms': ball_ms, 'people_ms': people_ms, 'scene_ms': scene_ms}


def evaluate(root, clip, people_model, ball_model, crop_model, extra_transforms=None):
    transforms = {'local_search': None, **(extra_transforms or {})}
    rows = {mode: [] for mode in ('full_frame', *transforms)}
    base = BallTrack()
    trackers = {mode: BallTrack() for mode in transforms}
    previous, anchor = None, None
    cuts = []
    searches = {mode: [] for mode in transforms}
    for index, frame in enumerate(clip['frames']):
        number = frame['source_frame']
        image = cv2.imread(str(root / frame['image']))
        if image is None or image.shape[:2] != (clip['height'], clip['width']):
            raise ValueError(f'Bad input frame: {number}')
        if index == 0:
            for _ in range(5):
                bench.detect(people_model, image, 0, 1280, .2)
                bench.detect(ball_model, image, 0, 960, .05)
                for transform in transforms.values():
                    detect_crop(crop_model, image, (clip['width']/2, clip['height']/2), transform)
        started = time.perf_counter()
        thumbnail = cv2.cvtColor(cv2.resize(image, (160, 90)), cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([thumbnail], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(histogram, histogram)
        if (previous is not None
                and cv2.compareHist(previous, histogram, cv2.HISTCMP_BHATTACHARYYA) > .65):
            base.reset()
            for tracker in trackers.values():
                tracker.reset()
            anchor = None
            cuts.append(number)
        previous = histogram
        scene_ms = (time.perf_counter() - started) * 1000
        detected, people_ms = bench.elapsed_call(lambda: bench.detect(people_model, image, 0, 1280, .2))
        people = [box for box, _ in detected]
        raw, ball_ms = bench.elapsed_call(lambda: bench.detect(ball_model, image, 0, 960, .05))
        started = time.perf_counter()
        full = candidates(image, raw, people)
        ball_ms += (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        base_obs = base.update(number, full, global_search=True)
        base_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        anchor, region = search_region(trackers['local_search'], anchor, number, full)
        trigger_ms = (time.perf_counter() - started) * 1000

        truth = bench.ground_truth(frame)
        top = max(raw, key=lambda pair: pair[1], default=None)
        rows['full_frame'].append(frame_row(base_obs, frame, truth, top, ball_ms+base_ms, people_ms, scene_ms))
        variants = tuple(transforms) if index % 2 == 0 else tuple(reversed(transforms))
        for mode in variants:
            started = time.perf_counter()
            obs, raw_crop, accepted_crop = update_with_crop(
                trackers[mode], number, full, image, people, crop_model, region, transforms[mode])
            track_ms = trigger_ms + (time.perf_counter() - started) * 1000
            if mode == 'local_search' and obs['state'] == 'observed' and any(
                    obs['bbox'] is item['bbox'] for item in full):
                anchor = (center(obs['bbox']), number)
            rows[mode].append(frame_row(obs, frame, truth, top, ball_ms+track_ms, people_ms, scene_ms))
            if region is not None:
                searches[mode].append(search_row(number, track_ms-base_ms, truth, obs, raw_crop, accepted_crop))
    result = {'details': rows, 'scene_cuts': cuts, 'searches': searches.pop('local_search')}
    if searches:
        result['extra_searches'] = searches
    return result


def summarize(clips, fps, modes=MODES):
    metrics = {}
    for mode in modes:
        rows = [row for clip in clips for row in clip['details'][mode]]
        score = bench.summarize(rows)
        runs = [bench.summarize(clip['details'][mode]) for clip in clips]
        score['longest_correct_run_frames'] = max(run['longest_correct_run_frames'] for run in runs)
        score['correct_segments'] = sum(run['correct_segments'] for run in runs)
        times = bench.np.array([row['ball_ms']+row['people_ms']+row['scene_ms'] for row in rows])
        score.update(median_vision_ms=round(float(bench.np.median(times)), 2),
                     p95_vision_ms=round(float(bench.np.percentile(times, 95)), 2),
                     frames_within_budget=int((times <= 1000/fps).sum()))
        metrics[mode] = score
    searches = [row for clip in clips for row in clip['searches']]
    metrics['searches'] = {'triggered_frames': len(searches),
                           'raw_correct_frames': sum(row['raw_within_20px'] for row in searches),
                           'accepted_correct_frames': sum(row['accepted_within_20px'] for row in searches),
                           'emitted_crop_frames': sum(row['emitted_crop'] for row in searches),
                           'median_incremental_ms': round(float(bench.np.median(
                               [row['incremental_ms'] for row in searches])), 2) if searches else None}
    return metrics


def signature(rows):
    return [(row['source_frame'], row['state'], row['x'], row['y']) for row in rows]


def main():
    bench.pilot.choose_device()
    checkpoint = bench.read_json(WEIGHTS_RUN / 'trained_checkpoint.json')
    weights = WEIGHTS_RUN / checkpoint['checkpoint']
    if bench.digest(weights) != checkpoint['sha256']:
        raise ValueError('Trained checkpoint changed')
    people_model = bench.pilot.YOLO(str(bench.pilot.BASELINE))
    ball_model = bench.pilot.YOLO(str(weights))
    crop_model = bench.pilot.YOLO(str(weights))
    report = {'protocol': {
        'checkpoint_sha256': checkpoint['sha256'], 'crop_side_px': CROP_SIDE,
        'crop_imgsz': CROP_SIZE, 'crop_conf': CROP_CONF, 'full_imgsz': 960, 'full_conf': .05,
        'tolerance_px': 20, 'budget_ms': 40,
        'timing_scope': 'Scene-cut check, people and ball inference, filters, tracking. Excludes frame I/O and match analysis.',
        'holdout_scope': 'New sequence SNMOT-123 from an already evaluated match (game 7).',
        'adoption_criteria': 'More correct frames, no additional wrong or absent marks, and p95 <= 40 ms on holdout.',
    }, 'batches': {}}
    development, holdout = [], []
    for name in (*BATCHES, HOLDOUT):
        root = WORK / name
        source = load_data(root)
        prior = None
        if name in BATCHES:
            baseline_path, key = BATCHES[name]
            prior = bench.read_json(WORK / baseline_path)
        batch = {'source_sha256': bench.digest(root / 'source_manifest.json'),
                 'review_sha256': bench.digest(root / 'negative_review.json'), 'clips': {}}
        for clip in source['clips']:
            sequence = clip['sequence']
            if clip['fps'] != 25:
                raise ValueError(f'Unexpected FPS for {sequence}')
            result = evaluate(root, clip, people_model, ball_model, crop_model)
            if prior is not None and signature(result['details']['full_frame']) != signature(
                    prior['clips'][sequence]['details'][key]):
                raise ValueError(f'Baseline replay changed for {sequence}')
            result['metrics'] = summarize([result], clip['fps'])
            batch['clips'][sequence] = result
            (holdout if name == HOLDOUT else development).append(result)
            print(sequence, {mode: result['metrics'][mode]['correct'] for mode in MODES},
                  result['metrics']['searches'], flush=True)
        report['batches'][name] = batch
    report['development'] = summarize(development, 25)
    report['holdout'] = summarize(holdout, 25)
    baseline, local = (report['holdout'][mode] for mode in MODES)
    report['passes_holdout'] = (local['correct'] > baseline['correct']
                                and local['wrong'] <= baseline['wrong']
                                and local['false_marks'] <= baseline['false_marks']
                                and local['p95_vision_ms'] <= 40)
    OUT.mkdir(exist_ok=True)
    bench.write_json(OUT / 'report.json', report)
    for split in ('development', 'holdout'):
        print(split, report[split], flush=True)


if __name__ == '__main__':
    main()
