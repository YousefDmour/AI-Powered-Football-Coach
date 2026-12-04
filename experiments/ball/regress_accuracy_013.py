"""Compare edge/off-pitch quality recovery with full fusion on reviewed clips.

All inference uses fixed rules from the production modules. Labels are consumed
only after both timelines have been generated, and are never used for tuning.
"""
from collections import Counter
from pathlib import Path
import time

import pandas as pd

from . import run_ball_pilot as p
from .run_grass_filter_001 import load_data
from vision.airborne_recovery import OffPitchRecovery
from vision.ball_fusion import BallFusion
from vision.ball_quality import horizontal_box_visible
from vision.ball_tracking import CrossScaleAssociation, center, outside_people, recover_closeup
from vision.evaluate_ball import evaluate
from vision.track_ball import detect


def track_observation(track, candidates, closeups):
    observation = track.update(*candidates)
    if observation['state'] != 'observed':
        observation = recover_closeup(*closeups) or observation
    return observation


def quality_candidates(width, streams):
    return [[candidate for candidate in stream
             if horizontal_box_visible(width, candidate['bbox'])]
            for stream in streams]


def main():
    output = p.ROOT / 'outputs/vision/accuracy_013/regression'
    if output.exists():
        raise FileExistsError('Choose an unused regression destination before rerunning')
    output.mkdir(parents=True)
    model_paths = (
        p.WORK / 'pilot_007_medium/training/weights/best.pt',
        p.WORK / 'pilot_010_medium_expanded/training/weights/best.pt',
    )
    expected_paths = (
        p.WORK / 'pilot_007_medium/trained_checkpoint.json',
        p.WORK / 'pilot_010_medium_expanded/trained_checkpoint.json',
    )
    for model_path, checkpoint_path in zip(model_paths, expected_paths):
        if p.digest(model_path) != p.read_json(checkpoint_path)['sha256']:
            raise ValueError(f'Checkpoint changed: {model_path}')
    code_files = (
        Path(__file__).resolve(),
        p.ROOT / 'vision/track_ball.py',
        p.ROOT / 'vision/ball_tracking.py',
        p.ROOT / 'vision/ball_fusion.py',
        p.ROOT / 'vision/airborne_recovery.py',
        p.ROOT / 'vision/ball_quality.py',
    )
    code_hashes = {str(path.relative_to(p.ROOT)): p.digest(path) for path in code_files}
    report = dict(
        code_sha256=code_hashes,
        models={str(path.relative_to(p.ROOT)): p.digest(path) for path in (*model_paths, p.BASELINE)},
        comparison='Full two-model fusion versus horizontal guard plus original-model off-pitch recovery',
        inference_settings=dict(scales=[960, 1280], ball_class=0, person_imgsz=1280,
                                person_confidence=.2, recovery_closeups=True, fusion_policy='full'),
        clips={},
        limits='Previously reviewed development/regression clips. No parameter tuning based on labels; '
               'no independent full-match accuracy or possession claim.',
    )
    models = [p.YOLO(str(path)) for path in model_paths]
    people_model = p.YOLO(str(p.BASELINE))
    cache = p.read_json(p.WORK / 'recovery_007/regression_medium.json')
    started = time.perf_counter()
    for dataset in ('cone_holdout_001', 'continuous_002'):
        source = p.WORK / dataset
        data = load_data(source)
        manifest_hash = p.digest(source / 'source_manifest.json')
        review_hash = p.digest(source / 'negative_review.json')
        for clip in data['clips']:
            sequence = clip['sequence']
            prior = cache[sequence]
            if prior['source_sha256'] != manifest_hash:
                raise ValueError(f'Source manifest mismatch: {sequence}')
            frames = clip['frames']
            if len(frames) != len(prior['cache']):
                raise ValueError(f'Cached frame count mismatch: {sequence}')
            for row, cached in zip(frames, prior['cache']):
                if row['source_frame'] != cached['source_frame']:
                    raise ValueError(f'Cached frame alignment mismatch: {sequence}')
            baseline_tracks = [CrossScaleAssociation(), CrossScaleAssociation()]
            quality_tracks = [CrossScaleAssociation(), CrossScaleAssociation()]
            baseline_fusion, quality_fusion = BallFusion(), BallFusion()
            off_pitch_track = OffPitchRecovery()
            baseline_rows, quality_rows, cut_frames = [], [], []
            clip_started = time.perf_counter()
            for row, cached in zip(frames, prior['cache']):
                number = row['source_frame']
                cut = bool(cached['cut'])
                if cut:
                    cut_frames.append(number)
                    for track in (*baseline_tracks, *quality_tracks):
                        track.reset()
                    baseline_fusion, quality_fusion = BallFusion(), BallFusion()
                    off_pitch_track.reset()
                image = p.cv2.imread(str(source / row['image']))
                if image is None:
                    raise ValueError(f'Cannot read {sequence} frame {number}')
                person_boxes = people_model.predict(image, classes=[0], conf=.2, imgsz=1280,
                                                    device=0, verbose=False)[0].boxes.xyxy.tolist()
                baseline_model_outputs, quality_model_outputs = [], []
                original_off_pitch = [[], []]
                for model_index, model in enumerate(models):
                    streams, closeups = [], [[], []]
                    for scale_index, (size, closeup_candidates) in enumerate(zip((960, 1280), closeups)):
                        rejected = original_off_pitch[scale_index] if model_index == 0 else None
                        candidates = detect(model, image, imgsz=size, ball_class=0,
                                            closeups=closeup_candidates, off_pitch=rejected,
                                            edge_guard=False)
                        for candidate in candidates:
                            candidate['near_person'] = not outside_people(candidate['bbox'], person_boxes)
                        streams.append(candidates)
                    guarded_streams = quality_candidates(image.shape[1], streams)
                    guarded_closeups = quality_candidates(image.shape[1], closeups)
                    baseline_model_outputs.append(track_observation(
                        baseline_tracks[model_index], streams, closeups))
                    quality_model_outputs.append(track_observation(
                        quality_tracks[model_index], guarded_streams, guarded_closeups))
                baseline = baseline_fusion.update(number, *baseline_model_outputs, cut=cut)
                quality = quality_fusion.update(number, *quality_model_outputs, cut=cut)
                recovery = off_pitch_track.update(*original_off_pitch, frame=number, cut=cut)
                if quality['state'] != 'observed' and recovery['state'] == 'observed':
                    quality = recovery
                baseline_rows.append(dict(source_frame=number, **baseline))
                quality_rows.append(dict(source_frame=number, **quality))
            # No visibility labels or reference coordinates enter inference above.
            labels = [dict(source_frame=row['source_frame'], visibility=row['visibility'],
                           center=center(row['bbox']) if row['visibility'] == 'visible' else None)
                      for row in frames]
            baseline_table, quality_table = pd.DataFrame(baseline_rows), pd.DataFrame(quality_rows)
            clip_output = output / sequence
            clip_output.mkdir()
            baseline_csv, quality_csv = clip_output / 'baseline.csv', clip_output / 'quality.csv'
            baseline_table.drop(columns=['bbox'], errors='ignore').to_csv(baseline_csv, index=False)
            quality_table.drop(columns=['bbox'], errors='ignore').to_csv(quality_csv, index=False)
            reference_path = clip_output / 'references.json'
            p.write_json(reference_path, dict(frames=labels, scene_cuts=cut_frames))
            baseline_score, quality_score = evaluate(baseline_table, labels), evaluate(quality_table, labels)
            report['clips'][sequence] = dict(
                dataset=dataset, source_manifest_sha256=manifest_hash,
                negative_review_sha256=review_hash,
                image_sha256={str(row['source_frame']): row['sha256'] for row in frames},
                baseline_csv_sha256=p.digest(baseline_csv), quality_csv_sha256=p.digest(quality_csv),
                references_sha256=p.digest(reference_path), processed_frames=len(frames),
                scene_cuts=cut_frames, baseline=baseline_score, quality=quality_score,
                quality_origins=dict(Counter(row['origin'] for row in quality_rows)),
                wall_seconds=round(time.perf_counter() - clip_started, 3),
            )
            p.write_json(output / 'report.json', report)
            print(sequence, {kind: {metric: score[metric] for metric in
                              ('correct_centers', 'wrong_centers_on_visible_frames',
                               'false_visible_on_not_visible_frames')}
                             for kind, score in (('baseline', baseline_score), ('quality', quality_score))},
                  flush=True)
    metrics = ('visible_annotated_frames', 'correct_centers', 'wrong_centers_on_visible_frames',
               'missed_visible_frames', 'reviewed_not_visible_frames',
               'false_visible_on_not_visible_frames', 'uncertain_frames_excluded')
    report['totals'] = {kind: {metric: sum(clip[kind][metric] for clip in report['clips'].values())
                             for metric in metrics}
                        for kind in ('baseline', 'quality')}
    report['all_cases_non_regressing'] = all(
        clip['quality']['correct_centers'] >= clip['baseline']['correct_centers']
        and clip['quality']['wrong_centers_on_visible_frames'] <= clip['baseline']['wrong_centers_on_visible_frames']
        and clip['quality']['false_visible_on_not_visible_frames'] <= clip['baseline']['false_visible_on_not_visible_frames']
        for clip in report['clips'].values())
    report['wall_seconds'] = round(time.perf_counter() - started, 3)
    p.write_json(output / 'report.json', report)
    print('totals', report['totals'], flush=True)


if __name__ == '__main__':
    main()
