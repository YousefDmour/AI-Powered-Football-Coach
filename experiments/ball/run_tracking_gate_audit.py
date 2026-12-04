"""Measure the player exclusion and two-frame confirmation separately."""
import argparse
from collections import Counter
import math
from pathlib import Path

from . import run_continuous_001 as bench
from .run_grass_filter_001 import load_data
from vision.ball_tracking import BallTrack, center, outside_people, valid_ball

WORK = bench.pilot.WORK
OUT = WORK / 'tracking_gate_audit_001'
WEIGHTS_RUN = WORK / 'pilot_003_hard_negatives'
MODES = {'strict': (True, True), 'no_player_veto': (False, True),
         'first_frame': (True, False), 'both': (False, False)}
BATCHES = {
    'cone_holdout_001': ('cone_holdout_001/comparison/report.json', 'hard_negative_candidate'),
    'continuous_001': ('pilot_003_hard_negatives/replay_continuous_001/report.json', 'hard_negative_candidate'),
    'continuous_002': ('pilot_003_hard_negatives/replay_continuous_002/report.json', 'hard_negative_candidate'),
    'size_filter_holdout_001': ('size_filter_001/holdout/report.json', 'strict_36'),
}


def correct_point(point, truth):
    return point is not None and truth is not None and math.dist(point, truth) <= 20


def attribute_loss(detections, truth, strict, selected):
    if truth is None or (strict['state'] == 'observed' and correct_point(selected, truth)):
        return None
    matching = [row for row in detections if correct_point(center(row['bbox']), truth)]
    if not matching:
        return 'no_candidate_near_ball'
    confident = [row for row in matching if row['confidence'] >= .06]
    if not confident:
        return 'low_confidence'
    appearance = [row for row in confident if row['appearance_pass']]
    if not appearance:
        return 'appearance_filter'
    if not any(row['person_pass'] for row in appearance):
        return 'player_veto'
    if strict['state'] == 'pending' and correct_point(selected, truth):
        return 'waiting_second_frame'
    return 'association_or_ambiguity'


def score(rows):
    stats = bench.summarize(rows)
    # This audit shares a single inference result across all four policies.
    stats.pop('median_ball_ms')
    stats.pop('median_people_plus_ball_ms')
    return stats


def evaluate_clip(root, clip, people_model, ball_model, previous):
    cv2 = bench.cv2
    trackers = {enabled: BallTrack() for enabled in (True, False)}
    rows = {name: [] for name in MODES}
    losses, examples, cuts = Counter(), [], []
    last_histogram = None
    for frame in clip['frames']:
        number = frame['source_frame']
        image = cv2.imread(str(root / frame['image']))
        if image is None or image.shape[:2] != (clip['height'], clip['width']):
            raise ValueError(f'Bad input frame: {number}')
        thumbnail = cv2.cvtColor(cv2.resize(image, (160, 90)), cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([thumbnail], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(histogram, histogram)
        if (last_histogram is not None and
                cv2.compareHist(last_histogram, histogram, cv2.HISTCMP_BHATTACHARYYA) > .65):
            for tracker in trackers.values():
                tracker.reset()
            cuts.append(number)
        last_histogram = histogram
        people = [box for box, _ in bench.detect(people_model, image, 0, 1280, .2)]
        raw = bench.detect(ball_model, image, 0, 960, .05)
        detections = [{'bbox': box, 'confidence': conf, 'appearance_pass': valid_ball(image, box),
                       'person_pass': outside_people(box, people)} for box, conf in raw]
        observations, points = {}, {}
        for use_veto, tracker in trackers.items():
            eligible = [r for r in detections if r['appearance_pass'] and (not use_veto or r['person_pass'])]
            obs = tracker.update(number, eligible, global_search=True)
            point = tracker.last_position if obs['state'] in ('pending', 'observed') else None
            observations[use_veto], points[use_veto] = obs, point
        truth = bench.ground_truth(frame)
        top = max(raw, key=lambda pair: pair[1], default=None)
        raw_point = center(top[0]) if top else None
        cause = attribute_loss(detections, truth, observations[True], points[True])
        if cause:
            losses[cause] += 1
            examples.append({'source_frame': number, 'cause': cause})
        for mode, (use_veto, wait_second) in MODES.items():
            obs = observations[use_veto]
            emit = obs['state'] == 'observed' or (obs['state'] == 'pending' and not wait_second)
            point = points[use_veto] if emit else None
            rows[mode].append({'source_frame': number, 'visibility': frame['visibility'],
                               'state': 'observed' if emit else obs['state'],
                               'x': point[0] if point else None, 'y': point[1] if point else None,
                               'error_px': math.dist(point, truth) if point and truth else None,
                               'raw_box': top[0] if top else None,
                               'raw_error_px': math.dist(raw_point, truth) if raw_point and truth else None,
                               'ball_ms': 0, 'people_ms': 0})
    signature = lambda items: [(r['source_frame'], r['state'], r['x'], r['y']) for r in items]
    if signature(rows['strict']) != signature(previous):
        raise ValueError(f"Baseline replay changed for {clip['sequence']}")
    metrics = {mode: score(items) for mode, items in rows.items()}
    if sum(losses.values()) != metrics['strict']['wrong'] + metrics['strict']['missed']:
        raise ValueError('Loss categories do not reconcile')
    return {'metrics': metrics, 'loss_reasons': dict(losses), 'scene_cuts': cuts,
            'loss_examples': examples, 'details': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    bench.pilot.choose_device()
    checkpoint = bench.read_json(WEIGHTS_RUN / 'trained_checkpoint.json')
    weights = WEIGHTS_RUN / checkpoint['checkpoint']
    if bench.digest(weights) != checkpoint['sha256']:
        raise ValueError('Trained model changed')
    OUT.mkdir()
    report = {'checkpoint_sha256': checkpoint['sha256'], 'modes': MODES,
              'scope': 'Diagnostic ablation on previously evaluated clips. Same size, color, pitch, association and confidence rules. One-frame output exposes a real selected pending observation; the internal tracker is unchanged.',
              'batches': {}, 'aggregate': {}, 'loss_reasons': {}}
    people_model = bench.pilot.YOLO(str(bench.pilot.BASELINE))
    ball_model = bench.pilot.YOLO(str(weights))
    clips = []
    losses = Counter()
    for name, (baseline_path, model_key) in BATCHES.items():
        root = WORK / name
        source = load_data(root)
        prior = bench.read_json(WORK / baseline_path)
        result = {}
        for clip in source['clips']:
            sequence = clip['sequence']
            replay = evaluate_clip(root, clip, people_model, ball_model, prior['clips'][sequence]['details'][model_key])
            result[sequence] = replay
            clips.append(replay)
            losses.update(replay['loss_reasons'])
            print(sequence, {m: (s['correct'], s['wrong'], s['false_marks']) for m, s in replay['metrics'].items()}, flush=True)
        report['batches'][name] = {'source_sha256': bench.digest(root/'source_manifest.json'),
                                   'review_sha256': bench.digest(root/'negative_review.json'), 'clips': result}
    for mode in MODES:
        metrics = [clip['metrics'][mode] for clip in clips]
        report['aggregate'][mode] = {k: sum(row[k] for row in metrics) for k in
                                     ('visible', 'correct', 'wrong', 'missed', 'reviewed_negative', 'false_marks', 'uncertain')}
        report['aggregate'][mode]['longest_correct_run_frames'] = max(r['longest_correct_run_frames'] for r in metrics)
    report['loss_reasons'] = dict(losses)
    bench.write_json(OUT/'report.json', report)
    print(report['aggregate'], report['loss_reasons'], flush=True)


if __name__ == '__main__':
    main()
