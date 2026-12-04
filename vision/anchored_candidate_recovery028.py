"""Pure experimental recovery of a measured current primary pair after a gap.

The frozen 028 V1 rule consumes numeric observations only. It reads no model,
image, source, reference or cache. Projection gates an existing measurement;
only an actual stronger current box center can be returned. Baseline observed
objects are always preserved, and recovered points never become anchors.
"""
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import math
from numbers import Integral, Real
from pathlib import Path


PROTOCOL_SHA256 = 'de14dd8616587153243d4ed52a9646f9944fe5b9c9c4ab3a1342a915a43d6420'
RECOVERY_PROFILE = {
    'schema': 'anchored_current_primary_pair028',
    'version': 'strict_baseline_anchor_pair_v1',
    'status': 'one_predeclared_experiment_not_promoted',
    'protocol_sha256': PROTOCOL_SHA256,
    'baseline_anchor_observations': 2,
    'anchors_consecutive_source_frames': True,
    'anchor_min_confidence': .2,
    'pair_min_confidence': .12,
    'pair_stronger_confidence': .2,
    'pair_max_center_distance_pixels': 8.,
    'pair_min_iou': .4,
    'baseline_point_max_distance_to_each_pair_center_pixels': 8.,
    'pair_representatives_max_cluster_diameter_pixels': 20.,
    'maximum_anchor_age_seconds': .24,
    'maximum_motion_per_source_frame_pixels': 85.,
    'maximum_predicted_residual_pixels': 20.,
    'maximum_last_anchor_distance_pixels': '85*min(actual_anchor_age_frames,2)',
    'head_zone_x_min': .25,
    'head_zone_x_max': .75,
    'head_zone_y_min': 0.,
    'head_zone_y_max': .18,
    'input_scales': (960, 1280),
    'pair_representative': 'actual stronger current box center; equal confidence chooses960',
    'pair_selection': 'strongest motion-compatible representative; ties960then stable input order',
    'anchor_policy': 'only two consecutive validated baseline observations; no recovered anchor refresh',
    'ambiguity': 'all qualifying nonhead pair representatives form one complete-diameter20px cluster before motion gates',
    'observed_output': 'exact input object, including invalid observed evidence',
    'head_veto': 'authoritative current028 caller flag from filtered026 CSV; clear anchors and preserve input',
    'numeric_boundaries': 'inclusive with at most eight float ULPs of arithmetic roundoff',
    'limits': 'current agreement and accepted anchors do not prove ball identity or contact; head zones may block a real held or headed ball',
}


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _sequence(value):
    if value is None or isinstance(value, (str, bytes, Mapping)):
        return None
    try:
        return tuple(value)
    except TypeError:
        return None


def _box(value):
    values = _sequence(value)
    if values is None or len(values) != 4:
        return None
    values = tuple(_number(v) for v in values)
    if any(v is None for v in values):
        return None
    x1, y1, x2, y2 = values
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        return None
    if not math.isfinite((x2-x1)*(y2-y1)):
        return None
    return values


def _center(box):
    return box[0]+(box[2]-box[0])/2, box[1]+(box[3]-box[1])/2


def _at_most(value, limit):
    return math.isfinite(value) and value <= limit + 8*math.ulp(limit)


def _at_least(value, limit):
    return math.isfinite(value) and value + 8*math.ulp(limit) >= limit


def _iou(first, second):
    w = max(0., min(first[2], second[2])-max(first[0], second[0]))
    h = max(0., min(first[3], second[3])-max(first[1], second[1]))
    intersection = w*h
    union = ((first[2]-first[0])*(first[3]-first[1]) +
             (second[2]-second[0])*(second[3]-second[1])-intersection)
    if not math.isfinite(union) or union <= 0:
        return None
    return intersection/union


def _people(rows):
    rows = _sequence(rows)
    if rows is None:
        return None
    boxes = []
    for row in rows:
        if not isinstance(row, Mapping):
            return None
        box = _box(tuple(row.get(k) for k in ('x1', 'y1', 'x2', 'y2')))
        if box is None:
            return None
        boxes.append(box)
    return boxes


def _pool(rows, scale):
    rows = _sequence(rows)
    if rows is None:
        return None
    result = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            return None
        box, confidence = _box(row.get('bbox')), _number(row.get('confidence'))
        if box is None or confidence is None or not 0 <= confidence <= 1:
            return None
        result.append(dict(box=box, point=_center(box), confidence=confidence,
                           scale=scale, index=index))
    return result


def _head(point, people):
    for x1, y1, x2, y2 in people:
        rx, ry = (point[0]-x1)/(x2-x1), (point[1]-y1)/(y2-y1)
        if (_at_least(rx, .25) and _at_most(rx, .75) and
                _at_least(ry, 0.) and _at_most(ry, .18)):
            return True
    return False


def _pair_evidence(pair):
    return dict(first=dict(bbox=list(pair['first']['box']), confidence=pair['first']['confidence'],
                           scale=960, input_index=pair['first']['index']),
                second=dict(bbox=list(pair['second']['box']), confidence=pair['second']['confidence'],
                            scale=1280, input_index=pair['second']['index']),
                center_distance_pixels=pair['center_distance'], iou=pair['iou'],
                representative=dict(bbox=list(pair['representative']['box']),
                                    point=list(pair['representative']['point']),
                                    confidence=pair['representative']['confidence'],
                                    scale=pair['representative']['scale'],
                                    input_index=pair['representative']['index']))


def _ordered(pairs):
    return sorted(pairs, key=lambda pair: (-pair['representative']['confidence'],
        pair['representative']['scale'], pair['first']['index'], pair['second']['index']))


class AnchoredCandidateRecovery:
    """Apply frozen V1 to current numeric pools supplied by a source-bound caller.

    People are mappings containing x1/y1/x2/y2. Empty people is valid; unavailable
    or malformed people fails closed. Candidate mappings contain bbox/confidence.
    Pool source/emission-frame provenance is the caller's responsibility. None
    denotes an incomplete scale, while [] denotes a measured empty scale.

    Invalid source indices, flags or a nonmapping baseline clear history and
    raise. Other invalid evidence preserves the exact baseline object. On an
    observed row it also clears anchor history. An unobserved invalid row cannot
    refresh anchors; previous validated anchors remain subject to their expiry.
    """
    def __init__(self, fps):
        fps = _number(fps)
        if fps is None or fps <= 0:
            raise ValueError('fps must be a positive finite actual number')
        self.fps = fps
        self._anchors = deque(maxlen=2)
        self._last_frame = None
        self.last = None

    @staticmethod
    def policy_dependencies():
        return ()

    @staticmethod
    def profile():
        result = deepcopy(RECOVERY_PROFILE)
        result['implementation_module_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        result['dependency_module_sha256'] = {}
        return result

    def _clear(self):
        self._anchors.clear()

    def _finish(self, baseline, reason, *, applied=False, result=None):
        self.last.update(reason=reason, applied=applied,
            anchor_count=len(self._anchors),
            anchor_frames=[a['source_frame'] for a in self._anchors],
            anchors=deepcopy(list(self._anchors)))
        return baseline if result is None else result

    def _invalid_evidence(self, baseline, reason):
        if baseline.get('state') == 'observed':
            self._clear()
        return self._finish(baseline, reason)

    def _frame(self, source_frame):
        if (isinstance(source_frame, bool) or not isinstance(source_frame, Integral)
                or source_frame < 0 or _number(source_frame) is None or
                self._last_frame is not None and source_frame <= self._last_frame):
            self._clear()
            self.last = dict(version=RECOVERY_PROFILE['version'], applied=False,
                reason='invalid_source_frame', anchor_count=0, anchor_frames=[])
            raise ValueError('source_frame must be a nonnegative globally increasing integer')
        return int(source_frame)

    @staticmethod
    def _baseline_point(baseline):
        x, y, confidence = (_number(baseline.get(k)) for k in ('x', 'y', 'confidence'))
        if x is None or y is None or x < 0 or y < 0 or confidence is None or not 0 <= confidence <= 1:
            return None
        if not _at_least(confidence, .2):
            return None
        if baseline.get('bbox') is not None:
            box = _box(baseline['bbox'])
            if box is None or not box[0] <= x <= box[2] or not box[1] <= y <= box[3]:
                return None
        return x, y

    @staticmethod
    def _nonobserved_payload_valid(baseline):
        for key in ('x', 'y', 'confidence'):
            value = baseline.get(key)
            if value is None:
                continue
            numeric = _number(value)
            if numeric is None or numeric < 0 or key == 'confidence' and numeric > 1:
                return False
        if baseline.get('bbox') is not None and _box(baseline['bbox']) is None:
            return False
        return True

    def update(self, source_frame, baseline, primary960, primary1280, people, *,
               cut=False, head_veto=False):
        source_frame = self._frame(source_frame)
        if not isinstance(baseline, Mapping) or type(cut) is not bool or type(head_veto) is not bool:
            self._clear()
            self.last = dict(version=RECOVERY_PROFILE['version'], applied=False,
                reason='invalid_baseline_or_flags', anchor_count=0, anchor_frames=[])
            raise ValueError('baseline must be a mapping and cut/head_veto must be bool')
        gap = self._last_frame is not None and source_frame != self._last_frame+1
        self._last_frame = source_frame
        if cut or gap:
            self._clear()
        self.last = dict(version=RECOVERY_PROFILE['version'], source_frame=source_frame,
            applied=False, baseline_state=baseline.get('state') if isinstance(baseline.get('state'), str) else None,
            history_cleared_by_cut=cut, history_cleared_by_source_gap=gap,
            qualifying_pair_count=0, head_excluded_pair_count=0,
            cluster_diameter_pixels=None)
        if head_veto:
            self._clear()
            return self._finish(baseline, 'preserve_current_head_veto')
        if self._anchors:
            age = source_frame-self._anchors[-1]['source_frame']
            self.last['anchor_age_frames'] = age
            try:
                age_seconds = age/self.fps
            except OverflowError:
                age_seconds = math.inf
            self.last['anchor_age_seconds'] = age_seconds if math.isfinite(age_seconds) else None
            if not _at_most(age_seconds, .24):
                self._clear()
                self.last['history_cleared_by_expiry'] = True
        state = baseline.get('state')
        if state not in ('observed', 'unknown', 'pending'):
            return self._invalid_evidence(baseline, 'invalid_baseline_state')
        if state != 'observed' and not self._nonobserved_payload_valid(baseline):
            return self._invalid_evidence(baseline, 'invalid_nonobserved_numeric_evidence')
        person_boxes = _people(people)
        if person_boxes is None:
            return self._invalid_evidence(baseline, 'invalid_current_people')
        first, second = _pool(primary960, 960), _pool(primary1280, 1280)
        if first is None or second is None:
            return self._invalid_evidence(baseline, 'invalid_or_incomplete_current_scale')
        pairs = []
        for a in first:
            for b in second:
                if (not _at_least(a['confidence'], .12) or not _at_least(b['confidence'], .12)
                        or not _at_least(max(a['confidence'], b['confidence']), .2)):
                    continue
                distance, iou = math.dist(a['point'], b['point']), _iou(a['box'], b['box'])
                if not _at_most(distance, 8.) or iou is None or not _at_least(iou, .4):
                    continue
                if _head(a['point'], person_boxes) or _head(b['point'], person_boxes):
                    self.last['head_excluded_pair_count'] += 1
                    continue
                representative = a if a['confidence'] >= b['confidence'] else b
                pairs.append(dict(first=a, second=b, center_distance=distance,
                                  iou=iou, representative=representative))
        self.last['qualifying_pair_count'] = len(pairs)
        if not pairs:
            return self._invalid_evidence(baseline, 'no_qualifying_current_pair')
        diameter = max((math.dist(a['representative']['point'], b['representative']['point'])
                        for index, a in enumerate(pairs) for b in pairs[index+1:]), default=0.)
        self.last['cluster_diameter_pixels'] = diameter if math.isfinite(diameter) else None
        self.last['cluster_diameter_nonfinite'] = not math.isfinite(diameter)
        if not _at_most(diameter, 20.):
            return self._invalid_evidence(baseline, 'ambiguous_complete_pair_cluster')
        if state == 'observed':
            point = self._baseline_point(baseline)
            if point is None:
                self._clear()
                return self._finish(baseline, 'preserve_observed_invalid_anchor')
            matching = [p for p in pairs if _at_most(math.dist(point, p['first']['point']), 8.)
                        and _at_most(math.dist(point, p['second']['point']), 8.)]
            if not matching:
                self._clear()
                return self._finish(baseline, 'preserve_observed_without_pair_anchor')
            if self._anchors:
                previous = self._anchors[-1]
                anchor_gap = source_frame != previous['source_frame']+1
                step_invalid = not _at_most(math.dist(point, previous['point']), 85.)
                if anchor_gap or step_invalid:
                    self.last['history_restarted_by_observed_anchor_gap'] = anchor_gap
                    self.last['history_restarted_by_observed_anchor_step'] = step_invalid
                    self._clear()
            chosen = _ordered(matching)[0]
            self._anchors.append(dict(source_frame=source_frame, point=point,
                confidence=float(baseline['confidence']), supporting_pair=_pair_evidence(chosen)))
            return self._finish(baseline, 'preserve_observed_validated_anchor')
        if len(self._anchors) != 2:
            return self._finish(baseline, 'insufficient_baseline_anchors')
        older, newer = self._anchors
        assert newer['source_frame'] == older['source_frame']+1
        age = source_frame-newer['source_frame']
        velocity = tuple(b-a for a, b in zip(older['point'], newer['point']))
        try:
            predicted = tuple(p+age*v for p, v in zip(newer['point'], velocity))
        except OverflowError:
            return self._finish(baseline, 'nonfinite_projected_gate_geometry')
        if not all(math.isfinite(v) for v in (*velocity, *predicted)):
            return self._finish(baseline, 'nonfinite_projected_gate_geometry')
        self.last.update(anchor_age_frames=age, anchor_age_seconds=age/self.fps,
                         velocity_pixels_per_source_frame=list(velocity),
                         projected_gate_point=list(predicted))
        compatible = []
        for pair in pairs:
            point = pair['representative']['point']
            residual = math.dist(point, predicted)
            last_distance = math.dist(point, newer['point'])
            if _at_most(residual, 20.) and _at_most(last_distance, 85.*min(age, 2)):
                compatible.append(pair)
        self.last['motion_compatible_pair_count'] = len(compatible)
        if not compatible:
            return self._finish(baseline, 'no_motion_compatible_current_pair')
        selected = _ordered(compatible)[0]
        representative = selected['representative']
        self.last.update(selected_pair=_pair_evidence(selected),
            selected_projected_residual_pixels=math.dist(representative['point'], predicted),
            selected_last_anchor_distance_pixels=math.dist(representative['point'], newer['point']))
        result = dict(baseline, state='observed', x=representative['point'][0],
            y=representative['point'][1], confidence=representative['confidence'],
            bbox=list(representative['box']), origin='anchored_current_pair028')
        return self._finish(baseline, 'recovered_current_primary_pair', applied=True, result=result)
