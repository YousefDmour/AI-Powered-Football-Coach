"""Dense, frame-masked person detection and identity-continuity diagnostics.

This is a gated linear assignment evaluation, not HOTA, IDF1 or official MOT
scoring. Identity continuity is measured only while ground truth remains visible
on consecutive evaluated frames. Absence, scene cuts and unannotated frame gaps
start a new identity scope rather than inventing evidence between annotations.
"""
from collections import Counter, defaultdict
from collections.abc import Mapping
import math
import numbers

import lap
import numpy as np


_COORDINATES = ('x1', 'y1', 'x2', 'y2')


def _identity(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, numbers.Real):
        if not math.isfinite(float(value)):
            return None
        return str(int(value)) if float(value).is_integer() else str(value)
    try:
        if bool(value != value):
            return None
    except (TypeError, ValueError):
        return None
    return str(value)


def _frame(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Frame numbers must be finite nonnegative integers') from error
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(number) or number < 0 or number != int(number):
        raise ValueError('Frame numbers must be finite nonnegative integers')
    return int(number)


def _records(rows):
    if hasattr(rows, 'to_dict'):
        rows = rows.to_dict('records')
    try:
        result = list(rows)
    except TypeError as error:
        raise ValueError('Tracking inputs must be rows of dictionaries or a dataframe') from error
    if any(not isinstance(row, Mapping) for row in result):
        raise ValueError('Tracking inputs must contain dictionary rows')
    return result


def _normalize(rows, identity_key, required_identity):
    result = defaultdict(list)
    identities = set()
    for row in _records(rows):
        try:
            frame = _frame(row['source_frame'])
            box = tuple(float(row[key]) for key in _COORDINATES)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError('Every tracking row needs a valid source_frame and finite box') from error
        if not all(math.isfinite(value) for value in box) or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('Boxes must be finite and have positive width and height')
        identity = _identity(row.get(identity_key))
        if identity is None and required_identity:
            raise ValueError('Ground-truth person_id must be present')
        if identity is not None:
            key = (frame, identity)
            if key in identities:
                raise ValueError(f'Duplicate {identity_key} in one source frame')
            identities.add(key)
        result[frame].append(dict(source_frame=frame, identity=identity, bbox=box,
                                  team=_identity(row.get('team')), role=_identity(row.get('role'))))
    return result


def _iou(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0., right-left) * max(0., bottom-top)
    union = ((first[2]-first[0])*(first[3]-first[1])
             + (second[2]-second[0])*(second[3]-second[1]) - intersection)
    return intersection / union if union > 0 else 0.


def _assignment(ground_truth, predictions, threshold):
    if not ground_truth or not predictions:
        return []
    overlaps = np.asarray([[_iou(gt['bbox'], pred['bbox']) for pred in predictions]
                           for gt in ground_truth], dtype=float)
    eligible = overlaps >= threshold
    # A reward larger than every possible total-IoU difference ensures that
    # an invalid high-IoU pairing cannot sacrifice a second eligible match.
    bonus = min(overlaps.shape) + 1
    costs = np.where(eligible, -(bonus + overlaps), 0.)
    _, assignment, _ = lap.lapjv(costs, extend_cost=True)
    return [(index, int(prediction), float(overlaps[index, prediction]))
            for index, prediction in enumerate(assignment)
            if prediction >= 0 and eligible[index, prediction]]


def _known_team(value):
    return value is not None and value.lower() not in {'unknown', 'unclassified'}


def evaluate(tracks, annotations, evaluated_frames=None, scene_cuts=(), threshold=.5):
    """Evaluate person rows using gated maximum-cardinality, maximum-IoU assignment.

    ``tracks`` and ``annotations`` accept dataframes or dictionary rows. GT rows
    require person_id; prediction track_id may be empty, which still permits a
    spatial detection match but contributes no identity evidence. Optional team
    and role labels are reported without assuming a kit-to-team mapping.

    By default only frames containing GT rows are evaluated. To include reviewed
    empty frames, explicitly provide evaluated_frames. Predictions on all other
    frames are ignored, and gaps in that frame mask reset identity history.

    A switch changes the last matched valid ID while the same GT person remains
    visible on consecutive evaluated frames, including across a detection miss.
    A fragment is matched -> missed -> matched within that visible span. Missing
    tracker IDs have separate identity-gap counts and never become fake IDs.
    """
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, numbers.Real) or not math.isfinite(float(threshold)) or not 0 < threshold <= 1:
        raise ValueError('IoU threshold must be finite and in (0, 1]')
    ground_truth = _normalize(annotations, 'person_id', True)
    predictions = _normalize(tracks, 'track_id', False)
    if evaluated_frames is None:
        frames = sorted(ground_truth)
    else:
        values = [_frame(value) for value in evaluated_frames]
        if len(values) != len(set(values)):
            raise ValueError('Duplicate evaluated frame')
        frames = sorted(values)
        if not set(ground_truth).issubset(frames):
            raise ValueError('Ground-truth rows fall outside evaluated_frames')
    cuts = {_frame(frame) for frame in scene_cuts}
    selected = set(frames)
    counts = Counter()
    state = {}
    previous_frame = None
    scope = -1
    prediction_tracks = set()
    identity_map = defaultdict(Counter)
    details, unmatched_ground_truth, per_frame = [], [], []
    for frame in frames:
        if previous_frame is None or frame != previous_frame+1 or frame in cuts:
            state.clear()
            scope += 1
        previous_frame = frame
        expected, actual = ground_truth.get(frame, []), predictions.get(frame, [])
        visible = {row['identity'] for row in expected}
        state = {person: value for person, value in state.items() if person in visible}
        assigned = _assignment(expected, actual, threshold)
        by_person = {gt_index: (prediction_index, overlap)
                     for gt_index, prediction_index, overlap in assigned}
        counts['gt'] += len(expected)
        counts['predictions'] += len(actual)
        counts['matched'] += len(assigned)
        for row in actual:
            if row['identity'] is not None:
                prediction_tracks.add((scope, row['identity']))
        per_frame.append(dict(frame=frame, ground_truth_boxes=len(expected), prediction_boxes=len(actual),
                              matched_boxes=len(assigned), missed_boxes=len(expected)-len(assigned),
                              unmatched_predictions=len(actual)-len(assigned), identity_scope=scope))
        for index, gt in enumerate(expected):
            person = gt['identity']
            history = state.setdefault(person, dict(last_id=None, ever_detected=False,
                                                    detection_gap=0, identity_gap=False))
            match = by_person.get(index)
            track = None
            if match is None:
                counts['misses'] += 1
                if history['detection_gap'] == 0:
                    counts['detection_gap_episodes'] += 1
                history['detection_gap'] += 1
                unmatched_ground_truth.append(dict(frame=frame, person_id=person,
                                                   expected_team=gt['team'], expected_role=gt['role']))
            else:
                prediction_index, overlap = match
                pred = actual[prediction_index]
                track = pred['identity']
                if history['ever_detected'] and history['detection_gap']:
                    counts['fragments'] += 1
                history['ever_detected'] = True
                history['detection_gap'] = 0
                if track is None:
                    counts['unidentified_matches'] += 1
                if _known_team(gt['team']):
                    counts['team_matched'] += 1
                    counts['team_correct'] += pred['team'] == gt['team']
                    if _known_team(pred['team']):
                        counts['team_assigned'] += 1
                        counts['team_assigned_correct'] += pred['team'] == gt['team']
                details.append(dict(frame=frame, person_id=person, track_id=track,
                                    predicted_team=pred['team'], expected_team=gt['team'],
                                    expected_role=gt['role'], iou=overlap, identity_scope=scope))
            if track is None:
                counts['identity_gap_frames'] += 1
                if not history['identity_gap']:
                    counts['identity_gap_episodes'] += 1
                history['identity_gap'] = True
            else:
                counts['identified_matches'] += 1
                if history['last_id'] is not None:
                    counts['identity_transitions'] += 1
                    counts['switches'] += history['last_id'] != track
                    if history['identity_gap']:
                        counts['identity_gap_recoveries'] += 1
                history['last_id'] = track
                history['identity_gap'] = False
                identity_map[scope, track][person] += 1
    collisions = sum(len(people) > 1 for people in identity_map.values())
    minority = sum(sum(people.values())-max(people.values()) for people in identity_map.values())
    majority = sum(max(people.values()) for people in identity_map.values())
    ratio = lambda numerator, denominator: numerator/denominator if denominator else None
    return dict(
        evaluated_frames=frames, evaluated_frame_count=len(frames),
        ground_truth_boxes=counts['gt'], prediction_boxes=counts['predictions'],
        matched_boxes=counts['matched'], missed_boxes=counts['misses'],
        unmatched_predictions=counts['predictions']-counts['matched'],
        detection_recall=ratio(counts['matched'], counts['gt']),
        detection_precision=ratio(counts['matched'], counts['predictions']),
        id_switches=counts['switches'], identity_transitions_checked=counts['identity_transitions'],
        identity_switch_rate=ratio(counts['switches'], counts['identity_transitions']),
        fragments=counts['fragments'], detection_gap_frames=counts['misses'],
        detection_gap_episodes=counts['detection_gap_episodes'],
        unidentified_matched_boxes=counts['unidentified_matches'],
        identified_matched_boxes=counts['identified_matches'],
        identity_gap_frames=counts['identity_gap_frames'], identity_gap_episodes=counts['identity_gap_episodes'],
        identity_gap_recoveries=counts['identity_gap_recoveries'],
        identity_assignment_coverage=ratio(counts['identified_matches'], counts['gt']),
        scoped_prediction_tracks=len(prediction_tracks), matched_prediction_tracks=len(identity_map),
        identity_collisions=collisions, identity_collision_assignments=minority,
        identity_purity=ratio(majority, counts['identified_matches']), identity_scope_count=scope+1,
        identity_mapping=[dict(scope=key[0], track_id=key[1], person_matches=dict(value))
                          for key, value in sorted(identity_map.items())],
        team_annotated_matched_boxes=counts['team_matched'], correct_team_labels=counts['team_correct'],
        team_accuracy_on_matched=ratio(counts['team_correct'], counts['team_matched']),
        assigned_team_labels=counts['team_assigned'],
        assigned_team_accuracy=ratio(counts['team_assigned_correct'], counts['team_assigned']),
        ignored_prediction_boxes=sum(len(rows) for frame, rows in predictions.items() if frame not in selected),
        matching_iou_threshold=float(threshold),
        assignment='IoU-gated LAPJV: maximum eligible cardinality, then maximum summed IoU',
        continuity='Consecutive evaluated GT-visible spans; cuts, GT absence and annotation-mask gaps reset identity history',
        limits='Detection counts assume complete person labels on explicitly evaluated frames. '
               'Switches compare valid matched IDs while GT remains visible, including across misses. '
               'Fragments count matched-missed-matched detection episodes. Gap episodes include initial '
               'unmatched runs. Purity is matched-assignment majority purity scoped by cuts and mask gaps; '
               'it is not IDF1, HOTA or an official MOT metric. Correctness depends on annotation quality.',
        details=details, unmatched_ground_truth=unmatched_ground_truth, per_frame=per_frame,
    )
