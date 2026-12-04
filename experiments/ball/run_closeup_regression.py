"""Compare additive large-ball recovery against the fixed medium-model regression."""
from . import run_ball_pilot as p
from .run_grass_filter_001 import load_data
from vision.ball_tracking import CrossScaleAssociation, recover_closeup, center
from vision.track_ball import detect
from vision.evaluate_ball import evaluate
import pandas as pd


def main():
    model_path = p.WORK/'pilot_007_medium/training/weights/best.pt'
    provenance = p.read_json(p.WORK/'recovery_007/medium_cached.json')
    assert p.digest(model_path) == provenance['model_sha256']
    model = p.YOLO(str(model_path))
    cached = p.read_json(p.WORK/'recovery_007/regression_medium.json')
    report = dict(model_sha256=p.digest(model_path), datasets={})
    for name in ('cone_holdout_001', 'continuous_002'):
        root = p.WORK/name
        for clip in load_data(root)['clips']:
            sequence = clip['sequence']
            previous = cached[sequence]
            assert p.digest(root/'source_manifest.json') == previous['source_sha256']
            assert len(previous['cache']) == len(clip['frames'])
            tracker = CrossScaleAssociation()
            rows, baseline, labels, additions = [], [], [], []
            for frame, cache in zip(clip['frames'], previous['cache']):
                n = frame['source_frame']
                assert n == cache['source_frame']
                if cache['cut']:
                    tracker.reset()
                base = tracker.update(*cache['candidates'][:2])
                result = base
                if base['state'] != 'observed':
                    image = p.cv2.imread(str(root/frame['image']))
                    closeups = [[], []]
                    for size, candidates in zip((960,1280), closeups):
                        detect(model, image, imgsz=size, ball_class=0, closeups=candidates)
                    result = recover_closeup(*closeups) or base
                    if result['state'] == 'observed':
                        additions.append(dict(source_frame=n, **result))
                baseline.append(dict(source_frame=n, **base))
                rows.append(dict(source_frame=n, **result))
                labels.append(dict(source_frame=n, visibility=frame['visibility'],
                                   center=center(frame['bbox']) if frame['visibility']=='visible' else None))
            scores = dict(baseline=evaluate(pd.DataFrame(baseline), labels),
                          closeup=evaluate(pd.DataFrame(rows), labels), additions=additions,
                          source_manifest_sha256=p.digest(root/'source_manifest.json'),
                          negative_review_sha256=p.digest(root/'negative_review.json'))
            report['datasets'][sequence] = scores
            print(sequence, {k:{m:v[m] for m in ('correct_centers','wrong_centers_on_visible_frames','false_visible_on_not_visible_frames')} for k,v in scores.items() if k in ('baseline','closeup')}, flush=True)
    p.write_json(p.WORK/'recovery_007/closeup_regression.json', report)


if __name__ == '__main__':
    main()
