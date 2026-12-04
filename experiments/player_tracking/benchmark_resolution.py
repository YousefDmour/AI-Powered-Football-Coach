"""Fixed 1920-pixel person inference comparison; production settings stay unchanged.

The three dense clips are run in fixed order even if one fails. Sparse manual
checks run only if no dense clip regresses on detection or identity diagnostics.
"""
# Import first: registers the existing project-local CUDA packages and disables
# automatic Ultralytics installation before importing the tracker.
from experiments.ball import run_ball_pilot as p
from experiments.player_tracking.score_candidates import references
from vision.team_tracking import run
from vision.player_tracking_metrics import evaluate
from vision.evaluate_tracking import evaluate as sparse_evaluate

import math
import statistics
import pandas as pd


ROOT = p.ROOT / 'outputs/vision/player_tracking_015'
CASES = (('provider', 187, 300), ('reserved', 149, 200), ('fresh', 116, 200))
CONFIGURATION = dict(imgsz=1920, conf=.2, tracker_type='botsort', buffer=90)
LARGER_IS_BETTER = ('detection_recall', 'detection_precision', 'identity_purity',
                    'identity_assignment_coverage')
SMALLER_IS_BETTER = ('id_switches', 'fragments', 'identity_collisions')


def validate_summary(summary, source, count, start=0, resolution=None):
    if summary['source_sha256'] != p.digest(source):
        raise ValueError('Tracker source hash mismatch')
    if summary['model_sha256'] != p.digest(p.BASELINE):
        raise ValueError('Tracker model hash mismatch')
    if summary['source_start_frame'] != start or summary['processed_frames'] != count:
        raise ValueError('Tracker frame window mismatch')
    if (summary['conf'] != .2 or summary['tracker_type'] != 'botsort'
            or summary['tracker_overrides'] or summary['track_buffer'] != 90):
        raise ValueError('Comparison must retain the baseline tracker configuration')
    if resolution is not None and summary['imgsz'] != resolution:
        raise ValueError('Unexpected image resolution')


def compare(baseline, candidate):
    regressions = []
    for key in LARGER_IS_BETTER:
        if baseline[key] is None or candidate[key] is None:
            raise ValueError(f'Cannot compare absent metric {key}')
        if candidate[key] < baseline[key] - 1e-12:
            regressions.append(key)
    for key in SMALLER_IS_BETTER:
        if candidate[key] > baseline[key]:
            regressions.append(key)
    keys = (*LARGER_IS_BETTER, *SMALLER_IS_BETTER, 'matched_boxes', 'prediction_boxes')
    return dict(no_regression=not regressions, regressed_metrics=regressions,
                deltas={key:candidate[key]-baseline[key] for key in keys})


def dense_score(path, source, labels, meta, count, resolution):
    summary = p.read_json(path / 'summary.json')
    validate_summary(summary, source, count, resolution=resolution)
    tracks = pd.read_csv(path / 'tracks.csv')
    score = evaluate(tracks, labels, evaluated_frames=range(count),
                     scene_cuts=summary['scene_cuts'])
    score.update(source_sha256=meta['source_sha256'],
                 provider_gt_sha256=meta['provider_gt_sha256'],
                 gameinfo_sha256=meta['gameinfo_sha256'],
                 tracker_summary=summary)
    return score


def main():
    report_path = ROOT / 'resolution_scores.json'
    plan_path = ROOT / 'resolution_plan.json'
    outputs = [ROOT / group / 'highres' for group, _, _ in CASES]
    outputs.append(ROOT / 'manual/highres')
    for path in (report_path, plan_path, *outputs):
        if path.exists():
            raise FileExistsError(f'Existing experiment is preserved: {path}')
    # Fail before GPU work if any baseline or data provenance is inconsistent.
    references_by_group = {}
    for group, sequence, count in CASES:
        labels, meta = references(sequence)
        if len(meta['frames']) != count:
            raise ValueError('Unexpected provider frame count')
        source = p.ROOT / f'outputs/vision/provider_validation_{sequence}/source.mp4'
        validate_summary(p.read_json(ROOT / group / 'baseline/summary.json'),
                         source, count, resolution=1280)
        references_by_group[group] = (labels, meta, source)
    p.choose_device()
    p.write_json(plan_path, dict(configuration=CONFIGURATION,
        baseline_imgsz=1280, ordered_cases=[dict(group=g, sequence=s, frames=n) for g,s,n in CASES],
        model_sha256=p.digest(p.BASELINE),
        manual_gate='Run sparse manual only if all dense clips have no decrease in detection recall/precision, '
                    'identity purity/coverage and no increase in switches, fragments or collision tracks.',
        limits='1920 resolution is fixed before this comparison. No weight training. '
               'Earlier development and reserved clips have already been inspected; fresh116 is an additional '
               'unseen-game regression case, not a full-match benchmark. Baseline/candidate wall throughput '
               'comes from separate runs, includes inference and video writing and is not a controlled timing trial.'))
    report = dict(configuration=CONFIGURATION, dense={}, manual=dict(status='pending_dense_gate'))
    for group, sequence, count in CASES:
        labels, meta, source = references_by_group[group]
        out = ROOT / group / 'highres'
        timings = []
        run(video=source, output=out, model=p.BASELINE, max_frames=count,
            frame_timings=timings, **CONFIGURATION)
        baseline = dense_score(ROOT / group / 'baseline', source, labels, meta, count, 1280)
        candidate = dense_score(out, source, labels, meta, count, 1920)
        if len(timings) != count or any(not math.isfinite(t) or t <= 0 for t in timings):
            raise ValueError('Incomplete candidate timing data')
        ordered = sorted(timings)
        candidate['frame_timing_ms'] = dict(count=len(timings),
            median=statistics.median(timings), p95=ordered[math.ceil(.95*len(ordered))-1])
        result = dict(sequence=sequence, baseline=baseline, highres=candidate,
                      comparison=compare(baseline, candidate))
        report['dense'][group] = result
        p.write_json(report_path, report)
        compact = {name:{k:score[k] for k in ('detection_recall', 'detection_precision',
            'id_switches', 'fragments', 'identity_purity')} for name,score in
            (('baseline',baseline),('highres',candidate))}
        compact['comparison'] = result['comparison']
        compact['processing_fps'] = dict(baseline=baseline['tracker_summary']['processing_fps'],
                                         highres=candidate['tracker_summary']['processing_fps'])
        print(group, compact, flush=True)
    if all(value['comparison']['no_regression'] for value in report['dense'].values()):
        source = p.ROOT / 'data/videos/sample.mp4'
        frozen = p.read_json(p.ROOT / 'data/validation/heldout_300_539.json')
        if p.digest(source) != frozen['sha256']['data/videos/sample.mp4']:
            raise ValueError('Manual source hash mismatch')
        annotations = p.ROOT / 'data/annotations/heldout_players_300_539.json'
        labels = p.read_json(annotations)['frames']
        original = ROOT / 'manual/baseline'
        validate_summary(p.read_json(original / 'summary.json'), source, 240, 300, 1280)
        out = ROOT / 'manual/highres'
        run(video=source, output=out, model=p.BASELINE, max_frames=240, start_frame=300,
            **CONFIGURATION)
        summary = p.read_json(out / 'summary.json')
        validate_summary(summary, source, 240, 300, 1920)
        report['manual'] = dict(status='evaluated', baseline=sparse_evaluate(pd.read_csv(original/'tracks.csv'),labels),
            highres=sparse_evaluate(pd.read_csv(out/'tracks.csv'),labels),
            source_sha256=p.digest(source), annotations_sha256=p.digest(annotations),
            tracker_summary=summary,
            limits='Five partly labelled frames; unlabelled predictions are not false positives. '
                   'Assistant visual labels need independent human review. Sampled ID changes do not '
                   'measure continuity between frames and are not IDF1 or HOTA.')
    else:
        report['manual'] = dict(status='skipped_dense_regression',
            reason='At least one dense case regressed; candidate is not eligible for adoption.',
            failed_cases=[group for group,value in report['dense'].items()
                          if not value['comparison']['no_regression']])
    report['decision'] = ('eligible_for_further_review' if report['manual']['status']=='evaluated'
                          else 'rejected_dense_regression')
    report['production_defaults_changed'] = False
    p.write_json(report_path, report)
    print('completed', report['decision'], report['manual']['status'], flush=True)


if __name__ == '__main__':
    main()
