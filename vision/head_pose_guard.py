"""Research-only current-pose gate over the frozen head-attachment V1 filter.

Consumes supplied global-coordinate pose observations; it loads no model, image,
checkpoint or video. Pose geometry is not proof of ball contact or identity.
Only a subset of current V1 suspects may be withheld. Every other result is the
original selected observation, including when V1 alone would have withheld it.
"""
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import math
from numbers import Integral
from pathlib import Path

from vision.head_attachment import HeadAttachmentFilter, _at_most, _box, _number, _track_id


POSE_MODEL_SHA256 = '869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0'
HEAD_POSE_PROFILE = {
    'schema': 'anatomical_head_gate026',
    'version': 'persistent_current_pose_head_v2',
    'status': 'research_only_unbenchmarked',
    'provenance': 'one anatomical revision declared in v2_protocol.json before pose outputs',
    'pose_checkpoint_sha256': POSE_MODEL_SHA256,
    'pose_box_confidence_minimum': .25,
    'minimum_current_person_pose_iou': .5,
    'association': 'one pose for current person; selected pose cannot match another current person',
    'keypoint_confidence_minimum': .5,
    'face_keypoint_indices': (0, 1, 2, 3, 4),
    'left_face_keypoint_indices': (1, 3),
    'right_face_keypoint_indices': (2, 4),
    'minimum_face_keypoints': 2,
    'minimum_face_span_pixels': 6.,
    'face_centroid': 'arithmetic mean of all confident facial indices 0..4',
    'face_span': 'max(max_x-min_x, max_y-min_y) of all confident facial indices',
    'maximum_ball_face_distance_spans': 1.5,
    'wrist_indices': (9, 10),
    'wrist_protection_radius_person_heights': .15,
    'elbow_wrist_pairs': ((7, 9), (8, 10)),
    'raised_elbow': 'confident elbow y strictly less than face centroid y',
    'missing_wrist': 'confidence below .5 or unavailable finite coordinates',
    'pose_window': 'same track max(3, ceil(.20*fps)) consecutive actual frames',
    'pose_warmup': 'count from first current V1 head match, before V1 confirmation',
    'missing_invalid_ambiguous_cut_gap': 'clear anatomical history; never use stale pose',
    'coordinate_system': 'all pose boxes and keypoints in current source-frame pixels',
    'output_policy': 'only withhold a subset of current V1 suspects; otherwise original baseline',
    'model_or_image_calls': 'none; observer is supplied separately',
    'limits': 'pose does not prove ball identity or contact; genuine headers may be withheld',
}


def _sequence(value):
    if isinstance(value, (str, bytes, Mapping)):
        return None
    try:
        return tuple(value)
    except TypeError:
        return None


def _row_box(row):
    if not isinstance(row, Mapping):
        return None
    return _box(tuple(row.get(key) for key in ('x1', 'y1', 'x2', 'y2')))


def _iou(first, second):
    width = max(0., min(first[2], second[2])-max(first[0], second[0]))
    height = max(0., min(first[3], second[3])-max(first[1], second[1]))
    intersection = width * height
    union = ((first[2]-first[0])*(first[3]-first[1]) +
             (second[2]-second[0])*(second[3]-second[1]) - intersection)
    if not math.isfinite(union) or not math.isfinite(intersection) or union <= 0:
        return None
    return intersection / union


def _xy(value):
    values = _sequence(value)
    if values is None or len(values) != 2:
        return None
    values = tuple(_number(number) for number in values)
    return None if any(number is None for number in values) else values


class HeadPoseGuard:
    """Gate frozen V1 using only current supplied, source-bound anatomical pose.

    ``update(source_frame, observation, player_rows, pose_by_track, cut=False)``
    returns a new dict. Only effective vetoes add ``head_pose_guard`` evidence to
    V1's withheld result and raw audit. ``last`` explains all preservation cases.
    The original baseline is returned exactly when the final gate does not veto.
    """

    def __init__(self, fps):
        self._geometry = HeadAttachmentFilter(fps)
        self.required_observations = self._geometry.required_observations
        self._pose_frames = deque(maxlen=self.required_observations)
        self._track = None
        self.last = None

    @staticmethod
    def policy_dependencies():
        return (Path(__file__).with_name('head_attachment.py'),)

    @staticmethod
    def profile():
        result = dict(HEAD_POSE_PROFILE)
        result['implementation_module_sha256'] = hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest()
        result['dependency_module_sha256'] = {
            'vision/' + path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in HeadPoseGuard.policy_dependencies()}
        result['geometry_profile'] = HeadAttachmentFilter.profile()
        return result

    def _clear(self):
        self._pose_frames.clear()
        self._track = None

    @staticmethod
    def _current_pose(source_frame, track, person_box, players, pose_by_track):
        evidence = {'available': False, 'positive': False}
        if not isinstance(pose_by_track, Mapping):
            return None, {**evidence, 'reason': 'current_pose_record_missing'}
        record = pose_by_track.get(track)
        if not isinstance(record, Mapping):
            return None, {**evidence, 'reason': 'current_pose_record_missing'}
        frame = record.get('source_frame')
        if (isinstance(frame, bool) or not isinstance(frame, Integral) or frame != source_frame):
            return None, {**evidence, 'reason': 'pose_source_frame_mismatch'}
        if not _track_id(record.get('track_id')) or record['track_id'] != track:
            return None, {**evidence, 'reason': 'pose_track_id_mismatch'}
        if record.get('model_sha256') != POSE_MODEL_SHA256:
            return None, {**evidence, 'reason': 'pose_model_sha256_mismatch'}
        poses = _sequence(record.get('poses'))
        if poses is None or not poses:
            return None, {**evidence, 'reason': 'current_pose_detections_missing'}
        matches = []
        for index, pose in enumerate(poses):
            if not isinstance(pose, Mapping):
                return None, {**evidence, 'reason': 'invalid_pose_record'}
            box = _box(pose.get('bbox'))
            confidence = _number(pose.get('confidence'))
            if box is None or confidence is None or not .25 <= confidence <= 1.:
                return None, {**evidence, 'reason': 'invalid_pose_box_or_confidence'}
            overlap = _iou(person_box, box)
            if overlap is None:
                return None, {**evidence, 'reason': 'invalid_pose_overlap_geometry'}
            if _at_most(.5, overlap):
                matches.append((index, pose, box, overlap, confidence))
        if len(matches) != 1:
            reason = 'ambiguous_current_pose_matches' if matches else 'no_current_pose_iou_match'
            return None, {**evidence, 'reason': reason, 'matching_pose_count': len(matches)}
        index, pose, box, overlap, confidence = matches[0]
        person_matches = 0
        for row in players:
            other_box = _row_box(row)
            if other_box is not None:
                other_overlap = _iou(other_box, box)
                if other_overlap is not None and _at_most(.5, other_overlap):
                    person_matches += 1
        if person_matches != 1:
            return None, {**evidence, 'reason': 'pose_matches_multiple_current_people',
                          'matching_person_count': person_matches}
        evidence.update(available=True, source_frame=source_frame, track_id=track,
                        model_sha256=POSE_MODEL_SHA256, pose_index=index,
                        pose_iou=overlap, pose_confidence=confidence)
        return pose, evidence

    @staticmethod
    def _anatomy(observation, person_box, pose, evidence):
        coordinates = _sequence(pose.get('keypoints_xy'))
        raw_confidence = _sequence(pose.get('keypoints_conf'))
        if (coordinates is None or raw_confidence is None or
                len(coordinates) != 17 or len(raw_confidence) != 17):
            return {**evidence, 'reason': 'invalid_keypoint_arrays'}
        confidence = tuple(_number(value) for value in raw_confidence)
        if any(value is None or not 0. <= value <= 1. for value in confidence):
            return {**evidence, 'reason': 'invalid_keypoint_confidence'}
        points = tuple(_xy(value) for value in coordinates)
        face = [index for index in range(5) if confidence[index] >= .5]
        if any(points[index] is None for index in face):
            return {**evidence, 'reason': 'invalid_confident_face_geometry'}
        if (len(face) < 2 or not any(index in face for index in (1, 3))
                or not any(index in face for index in (2, 4))):
            return {**evidence, 'reason': 'bilateral_confident_face_unavailable',
                    'confident_face_indices': face}
        face_x, face_y = zip(*(points[index] for index in face))
        center = (sum(face_x)/len(face), sum(face_y)/len(face))
        span = max(max(face_x)-min(face_x), max(face_y)-min(face_y))
        if not all(math.isfinite(value) for value in (*center, span, 1.5*span)):
            return {**evidence, 'reason': 'invalid_derived_face_geometry'}
        evidence = {**evidence, 'confident_face_indices': face,
                    'face_centroid_xy': center, 'face_span_pixels': span}
        if not _at_most(6., span):
            return {**evidence, 'reason': 'face_span_too_small'}
        ball = (float(observation['x']), float(observation['y']))
        wrist_radius = .15 * (person_box[3]-person_box[1])
        for wrist in (9, 10):
            if confidence[wrist] >= .5 and points[wrist] is not None:
                distance = math.dist(ball, points[wrist])
                if _at_most(distance, wrist_radius):
                    return {**evidence, 'reason': 'current_wrist_protects_ball',
                            'protecting_wrist': wrist, 'wrist_ball_distance_pixels': distance,
                            'wrist_protection_radius_pixels': wrist_radius}
        for elbow, wrist in ((7, 9), (8, 10)):
            if (confidence[elbow] >= .5 and points[elbow] is not None
                    and points[elbow][1] < center[1]
                    and (confidence[wrist] < .5 or points[wrist] is None)):
                return {**evidence, 'reason': 'raised_elbow_without_reliable_wrist',
                        'protecting_elbow': elbow, 'unreliable_wrist': wrist}
        if any(point is None and value >= .5 for point, value in zip(points, confidence)):
            return {**evidence, 'reason': 'invalid_confident_keypoint_geometry'}
        distance = math.dist(ball, center)
        radius = 1.5 * span
        if not _at_most(distance, radius):
            return {**evidence, 'reason': 'selected_ball_away_from_anatomical_head',
                    'ball_face_distance_pixels': distance, 'head_radius_pixels': radius}
        return {**evidence, 'positive': True, 'reason': 'current_anatomical_head_agreement',
                'ball_face_distance_pixels': distance, 'head_radius_pixels': radius}

    def update(self, source_frame, observation, player_rows, pose_by_track, cut=False):
        try:
            players = [] if player_rows is None else list(player_rows)
            shadow = self._geometry.update(source_frame, observation, players, cut=cut)
        except (TypeError, ValueError):
            self._clear()
            raise
        geometry = self._geometry.last
        if cut or geometry['history_cleared_by_source_gap']:
            self._clear()
        self.last = {
            'version': HEAD_POSE_PROFILE['version'], 'research_only': True,
            'applied': False, 'source_frame': int(source_frame),
            'required_observations': self.required_observations,
            'consecutive_anatomical_observations': 0,
            'v1_applied': geometry['applied'], 'v1_reason': geometry['reason'],
            'history_cleared_by_cut': bool(cut),
            'history_cleared_by_source_gap': geometry['history_cleared_by_source_gap'],
        }
        original = dict(observation)
        track = geometry.get('track_id')
        if not geometry['consecutive_head_observations'] or not _track_id(track):
            self._clear()
            self.last['reason'] = 'no_current_v1_head_match'
            return original
        candidates = [row for row in players if isinstance(row, Mapping)
                      and _track_id(row.get('track_id')) and row['track_id'] == track]
        person_box = _row_box(candidates[0]) if len(candidates) == 1 else None
        if person_box is None:
            self._clear()
            self.last['reason'] = 'current_person_geometry_unavailable'
            return original
        pose, evidence = self._current_pose(source_frame, track, person_box, players, pose_by_track)
        if pose is not None:
            evidence = self._anatomy(observation, person_box, pose, evidence)
        self.last['pose_evidence'] = evidence
        if not evidence['positive']:
            self._clear()
            self.last['reason'] = evidence['reason']
            return original
        if track != self._track:
            self._clear()
            self._track = track
        self._pose_frames.append(int(source_frame))
        self.last.update(track_id=track, consecutive_anatomical_observations=len(self._pose_frames),
                         pose_window_start_source_frame=self._pose_frames[0],
                         pose_window_end_source_frame=int(source_frame))
        if len(self._pose_frames) < self.required_observations:
            self.last['reason'] = 'consecutive_anatomical_window_incomplete'
        elif not geometry['applied']:
            self.last['reason'] = 'preserve_current_v1_decision'
        else:
            self.last.update(applied=True, reason='persistent_anatomical_head_attachment_suspect')
            shadow['head_pose_guard'] = deepcopy(self.last)
            return shadow
        return original
