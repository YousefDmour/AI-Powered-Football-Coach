"""Development-only local search using current measured detections, never interpolation.

Parameters are fixed before evaluation. References are loaded only after all
predictions have been produced. The existing baseline observations keep priority.
"""
import math
from pathlib import Path
import time

import pandas as pd

from . import run_ball_pilot as p
from vision.ball_tracking import center, outside_people
from vision.evaluate_ball import evaluate
from vision.track_ball import detect
from vision.validation import validate_cache


PARAMETERS = dict(radius=256, imgsz=960, ball_class=0, minimum_confidence=.35,
                  rival_confidence_margin=.1, rival_separation_pixels=20,
                  max_source_frame_age=10, max_displacement_pixels=85,
                  confirmations=2, person_margin=0, edge_guard=True)


def measured_point(row):
    if row.get('state') != 'observed':
        return None
    try:
        point = tuple(float(row[key]) for key in ('x', 'y'))
    except (KeyError, TypeError, ValueError):
        return None
    return point if all(math.isfinite(value) and value >= 0 for value in point) else None


def select_measurement(candidates, players, last_position):
    eligible = [candidate for candidate in candidates
                if math.isfinite(candidate['confidence'])
                and candidate['confidence'] >= PARAMETERS['minimum_confidence']
                and outside_people(candidate['bbox'], players, margin=PARAMETERS['person_margin'])]
    eligible.sort(key=lambda candidate: candidate['confidence'], reverse=True)
    if not eligible:
        return None
    best = eligible[0]
    if any(candidate['confidence'] >= best['confidence'] - PARAMETERS['rival_confidence_margin']
           and math.dist(center(candidate['bbox']), center(best['bbox'])) > PARAMETERS['rival_separation_pixels']
           for candidate in eligible[1:]):
        return None
    if math.dist(center(best['bbox']), last_position) > PARAMETERS['max_displacement_pixels']:
        return None
    return best


def main():
    source_root = p.ROOT / 'outputs/vision/provider_validation_187'
    work = p.ROOT / 'outputs/vision/accuracy_013'
    baseline_path = work / 'development/ball_tracks.csv'
    metadata = p.read_json(baseline_path.with_name('summary.json'))
    video = Path(metadata['source'])
    model_path = p.WORK / 'pilot_010_medium_expanded/training/weights/best.pt'
    model_hash = p.digest(model_path)
    if model_hash != p.read_json(p.WORK / 'pilot_010_medium_expanded/trained_checkpoint.json')['sha256']:
        raise ValueError('Primary checkpoint changed')
    source_hash = p.digest(video)
    if source_hash != metadata['source_sha256']:
        raise ValueError('Baseline source video changed')
    if source_hash != p.digest(source_root / 'source.mp4'):
        raise ValueError('Baseline does not use the expected provider video')
    players_path = source_root / 'current/players/tracks.csv'
    player_meta = p.read_json(players_path.with_name('summary.json'))
    start, count, fps = metadata['source_start_frame'], metadata['processed_frames'], metadata['source_fps']
    validate_cache(player_meta, video, start, count)
    if player_meta['source_fps'] != fps or player_meta['stride'] != 1:
        raise ValueError('Player cache frame rate or stride mismatch')
    baseline = pd.read_csv(baseline_path)
    numbers = baseline.source_frame.tolist()
    if len(set(numbers)) != len(numbers) or numbers != sorted(numbers):
        raise ValueError('Baseline frames must increase without duplicates')
    if any(int(number) != number or not start <= number < start + count for number in numbers):
        raise ValueError('Baseline frame outside metadata window')
    outputs = [work / name for name in ('roi_expanded_probe_predictions.csv', 'roi_expanded_probe_candidates.json', 'roi_expanded_probe.json')]
    if any(path.exists() for path in outputs):
        raise FileExistsError('Preserve existing ROI probe outputs before rerunning')
    players = {}
    for number, group in pd.read_csv(players_path).groupby('source_frame'):
        players[int(number)] = group[['x1', 'y1', 'x2', 'y2']].values.tolist()
    model = p.YOLO(str(model_path))
    cap = p.cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('Cannot open baseline source video')
    width, height = int(cap.get(3)), int(cap.get(4))
    cap.set(p.cv2.CAP_PROP_POS_FRAMES, start)
    emitted_position = None
    emitted_frame = None
    pending_position = None
    pending_frame = None
    previous_frame = None
    attempts, accepted, rows, records = 0, [], [], []
    cuts = set(metadata.get('scene_cuts', [])) | set(player_meta.get('scene_cuts', []))
    started = time.perf_counter()
    try:
        for baseline_row in baseline.to_dict('records'):
            number = int(baseline_row['source_frame'])
            if ((previous_frame is None and number != start)
                    or (previous_frame is not None and number != previous_frame + 1)):
                pending_position = pending_frame = None
                cap.set(p.cv2.CAP_PROP_POS_FRAMES, number)
            if number in cuts:
                emitted_position = emitted_frame = pending_position = pending_frame = None
            previous_frame = number
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode source frame {number}')
            result = dict(baseline_row)
            observed = measured_point(baseline_row)
            if baseline_row['state'] == 'observed':
                if observed is None:
                    raise ValueError('Observed baseline position is invalid')
                emitted_position, emitted_frame = observed, number
                pending_position = pending_frame = None
            elif (baseline_row['state'] == 'unknown' and emitted_position is not None
                  and 0 < number - emitted_frame <= PARAMETERS['max_source_frame_age']):
                attempts += 1
                x, y = map(round, emitted_position)
                radius = PARAMETERS['radius']
                crop = (max(0, x-radius), max(0, y-radius), min(width, x+radius), min(height, y+radius))
                candidates = detect(model, image, crop=crop, imgsz=PARAMETERS['imgsz'],
                                    ball_class=PARAMETERS['ball_class'], edge_guard=True)
                best = select_measurement(candidates, players.get(number, []), emitted_position)
                if best is None:
                    pending_position = pending_frame = None
                else:
                    point = center(best['bbox'])
                    confirmed = (pending_position is not None and pending_frame == number-1
                                 and math.dist(point, pending_position) <= PARAMETERS['max_displacement_pixels'])
                    pending_position, pending_frame = point, number
                    if confirmed:
                        result.update(state='observed', x=point[0], y=point[1],
                                      confidence=best['confidence'], origin='roi_measured_recovery')
                        emitted_position, emitted_frame = point, number
                        accepted.append(number)
                records.append(dict(source_frame=number, crop=list(crop), candidates=candidates,
                                    selected=best, emitted=result['state']=='observed'))
                if attempts % 25 == 0:
                    print('ROI attempted frames', attempts, 'accepted', len(accepted), flush=True)
            else:
                pending_position = pending_frame = None
            rows.append(result)
    finally:
        cap.release()
    prediction = pd.DataFrame(rows)
    observed_mask = baseline.state.eq('observed')
    for key in ('state', 'x', 'y', 'confidence', 'origin'):
        if key in baseline:
            left = baseline.loc[observed_mask, key].fillna('__missing__').tolist()
            right = prediction.loc[observed_mask, key].fillna('__missing__').tolist()
            if left != right:
                raise AssertionError('A baseline observed field was modified')
    # Evaluation references are intentionally not read until inference is complete.
    reference_path = source_root / 'labels.json'
    reference = p.read_json(reference_path)
    if reference['source_sha256'] != source_hash:
        raise ValueError('Evaluation reference belongs to another video')
    prediction.to_csv(outputs[0], index=False)
    p.write_json(outputs[1], records)
    report = dict(
        parameters=PARAMETERS, source_sha256=source_hash, model_sha256=model_hash,
        baseline_sha256=p.digest(baseline_path), players_sha256=p.digest(players_path),
        annotations_sha256=p.digest(reference_path), prediction_sha256=p.digest(outputs[0]),
        code_sha256=p.digest(Path(__file__).resolve()), attempted_frames=attempts,
        accepted_frames=accepted, processed_frames=len(rows),
        baseline=evaluate(baseline, reference['frames']), trial=evaluate(prediction, reference['frames']),
        baseline_observed_rows_preserved=True, wall_seconds=round(time.perf_counter()-started, 3),
        default_promoted=False,
        limits='Exploratory development probe on previously evaluated provider187. '
               'Search is driven only by previous emitted measurements and current image detections. '
               'No interpolation, predicted points or test-label-driven parameters; no independent accuracy claim.',
    )
    p.write_json(outputs[2], report)
    print({kind: {key: report[kind][key] for key in
                  ('correct_centers', 'wrong_centers_on_visible_frames', 'missed_visible_frames')}
           for kind in ('baseline', 'trial')}, flush=True)
    print('attempted', attempts, 'accepted', len(accepted), flush=True)


if __name__ == '__main__':
    main()
