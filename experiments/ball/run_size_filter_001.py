"""Compare the original 36-pixel upper size bound with a fixed 46-pixel bound."""
import argparse
from pathlib import Path

from . import run_continuous_001 as benchmark
from vision.ball_tracking import center, valid_ball

WORK = benchmark.pilot.WORK
OUT = WORK / 'size_filter_001'
HOLDOUT = WORK / 'size_filter_holdout_001'
DEVELOPMENT = ('cone_holdout_001', 'continuous_001', 'continuous_002')


def allow_up_to_46_pixels(frame, box):
    left, top, right, bottom = map(float, box)
    width, height = right - left, bottom - top
    if max(width, height) <= 36:
        return valid_ball(frame, box)
    if not (3 <= width <= 46 and 3 <= height <= 46 and .4 <= width / height <= 2.5):
        return False
    # Keep the same appearance checks for the newly eligible size range.
    cv2 = benchmark.cv2
    frame_h, frame_w = frame.shape[:2]
    x, y = map(int, center(box))
    radius = max(14, int(max(width, height) * 2))
    surroundings = frame[max(0, y-radius):min(frame_h, y+radius),
                         max(0, x-radius):min(frame_w, x+radius)]
    patch = frame[max(0, int(top)):min(frame_h, int(bottom)+1),
                  max(0, int(left)):min(frame_w, int(right)+1)]
    if not surroundings.size or not patch.size:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] <= 100) & (hsv[:, :, 2] >= 155)
    if float(white.mean()) < .20:
        return False
    hsv = cv2.cvtColor(surroundings, cv2.COLOR_BGR2HSV)
    grass = ((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 90)
             & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35))
    return float(grass.mean()) >= .35


def run_trial(source, output, weights):
    configs = [(name, weights, 0, 960) for name in ('strict_36', 'max_46')]
    benchmark.run(source, output, configs, {'max_46': allow_up_to_46_pixels})
    return benchmark.read_json(output / 'report.json')


def scores(reports):
    result = {}
    for mode in ('strict_36', 'max_46'):
        rows = [report['models'][mode] for report in reports]
        result[mode] = {key: sum(row[key] for row in rows) for key in
                        ('visible', 'correct', 'wrong', 'missed', 'reviewed_negative', 'false_marks', 'uncertain')}
        result[mode]['longest_correct_run_frames'] = max(row['longest_correct_run_frames'] for row in rows)
    return result


def qualifies(result):
    strict, candidate = result['strict_36'], result['max_46']
    return (candidate['correct'] > strict['correct'] and candidate['false_marks'] <= strict['false_marks']
            and candidate['wrong'] <= strict['wrong'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = WORK / 'pilot_003_hard_negatives'
    checkpoint = benchmark.read_json(root / 'trained_checkpoint.json')
    weights = root / checkpoint['checkpoint']
    if benchmark.digest(weights) != checkpoint['sha256']:
        raise ValueError('Trained checkpoint changed')
    OUT.mkdir()
    protocol = {
        'checkpoint_sha256': checkpoint['sha256'],
        'runner_sha256': benchmark.digest(Path(__file__)),
        'holdout_source_sha256': benchmark.digest(HOLDOUT / 'source_manifest.json'),
        'holdout_review_sha256': benchmark.digest(HOLDOUT / 'negative_review.json'),
        'comparison': 'Maximum side 36 vs 46 pixels; preserve the minimum size, aspect ratio, color, grass, person veto and tracker.',
        'acceptance': 'More correct positions without additional wrong positions or absent-frame marks, on both development and holdout.',
        'holdout_scope': 'A previously unused clip from a previously evaluated match. Single reviewed out-of-view interval; not a separate cone test.',
    }
    benchmark.write_json(OUT / 'protocol.json', protocol)
    development = []
    for name in DEVELOPMENT:
        report = run_trial(WORK / name, OUT / name, weights)
        if name == 'cone_holdout_001':
            previous = benchmark.read_json(WORK / name / 'comparison/report.json')
            prior = previous['clips']['SNMOT-128']['details']['hard_negative_candidate']
            actual = report['clips']['SNMOT-128']['details']['strict_36']
            if [(r['state'], r['x'], r['y']) for r in actual] != [(r['state'], r['x'], r['y']) for r in prior]:
                raise ValueError('Strict filter failed baseline replay')
        development.append(report)
    if (benchmark.digest(HOLDOUT / 'source_manifest.json') != protocol['holdout_source_sha256']
            or benchmark.digest(HOLDOUT / 'negative_review.json') != protocol['holdout_review_sha256']):
        raise ValueError('Reserved clip or review changed')
    holdout = run_trial(HOLDOUT, OUT / 'holdout', weights)
    dev_scores, holdout_scores = scores(development), scores([holdout])
    verdict = {'development': dev_scores, 'holdout': holdout_scores,
               'passed_development': qualifies(dev_scores), 'passed_holdout': qualifies(holdout_scores),
               'candidate_passed_both': qualifies(dev_scores) and qualifies(holdout_scores)}
    benchmark.write_json(OUT / 'verdict.json', verdict)
    print(verdict, flush=True)


if __name__ == '__main__':
    main()
