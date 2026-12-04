"""Research-only causal filter for a selected point persistently inside a head box.

This is one unbenchmarked geometry hypothesis. It makes no appearance, calibrated
camera-motion, physical-contact or ball-identity claim. It never generates or
reselects a ball, creates an owner, or calls image/model code. No runtime or CLI
integration is provided. A real airborne, headed or handheld ball may satisfy
this geometry; those risks require measured evaluation before any promotion.
"""
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import math
from numbers import Integral, Real
from pathlib import Path


HEAD_ATTACHMENT_PROFILE = {
    'schema': 'head_attachment_ball026',
    'version': 'persistent_normalized_head_v1',
    'status': 'research_only_unbenchmarked',
    'provenance': 'one hypothesis from new080 selected head impostor; no parameter sweep',
    'head_x_min': .25,
    'head_x_max': .75,
    'head_y_min': 0.,
    'head_y_max': .18,
    'maximum_relative_x_spread': .10,
    'maximum_relative_y_spread': .08,
    'minimum_observations': 3,
    'minimum_seconds': .20,
    'window_rule': 'max(3, ceil(.20 * fps)) consecutive actual source frames',
    'current_person': 'exactly one head match and one current row for its valid track_id',
    'coordinate_system': 'ball point relative to each current person bbox width and height',
    'camera_claim': 'bbox normalization only; no calibrated motion estimate',
    'output_policy': 'preserve exact selected observation or withhold its current point only',
    'gap_and_cut': 'clear history; valid current observation starts a new window',
    'memory_policy': 'required-window measurements only; no TTL or stale head memory',
    'appearance_or_image_model_calls': 'none',
    'limits': 'persistent real airborne, headed or handheld balls may be withheld',
}


def _number(value):
    """Finite, non-boolean numeric geometry; retain raw values in all outputs."""
    if isinstance(value, (bool, str, bytes)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _box(values):
    if isinstance(values, (str, bytes, Mapping)):
        return None
    try:
        values = tuple(values)
    except TypeError:
        return None
    if len(values) != 4:
        return None
    values = tuple(_number(value) for value in values)
    if any(value is None for value in values):
        return None
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        return None
    return values


def _at_most(value, limit):
    # Inclusive decimal boundaries can differ by a few float ULPs after bbox
    # normalization (for example .55 - .45). This is arithmetic roundoff only.
    return value <= limit + 8 * math.ulp(limit)


def _track_id(value):
    # Zero is a valid tracker ID. Booleans, missing IDs and unhashable containers
    # are not identities; no string conversion can merge distinct raw IDs.
    if isinstance(value, bool):
        return False
    return (isinstance(value, str) and bool(value.strip()) or
            isinstance(value, Integral) and value >= 0)


class HeadAttachmentFilter:
    """Withhold only a current observed point after persistent head geometry.

    ``update(source_frame, observation, player_rows, cut=False)`` returns a new
    dictionary. Non-withheld observations have exactly the input keys and values;
    diagnostics are available separately in ``last``. Withheld outputs alone add
    ``head_attachment_filter`` and ``head_attachment_audit`` records.

    Source frames must be nonnegative integers and globally strictly increasing,
    even across cuts. A rejected frame clears the run and raises ValueError while
    retaining the last accepted source-frame bound. A cut or a forward frame gap
    clears history before counting the current valid measurement as the first.
    """

    def __init__(self, fps):
        if (isinstance(fps, bool) or not isinstance(fps, Real) or
                not math.isfinite(fps) or fps <= 0):
            raise ValueError('fps must be a positive finite number')
        self.fps = float(fps)
        self.required_observations = max(3, math.ceil(.20 * self.fps))
        self._history = deque(maxlen=self.required_observations)
        self._track = None
        self._last_source_frame = None
        self.last = None

    @staticmethod
    def policy_dependencies():
        """No other project policy or inference module is imported."""
        return ()

    @staticmethod
    def profile():
        """Fresh, small profile including this implementation's source digest."""
        result = dict(HEAD_ATTACHMENT_PROFILE)
        result['implementation_module_sha256'] = hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest()
        result['dependency_module_sha256'] = {}
        return result

    def _clear(self):
        self._history.clear()
        self._track = None

    def _validate_frame(self, source_frame):
        if (isinstance(source_frame, bool) or not isinstance(source_frame, Integral)
                or source_frame < 0):
            self._clear()
            raise ValueError('source_frame must be a nonnegative integer')
        if (self._last_source_frame is not None and
                source_frame <= self._last_source_frame):
            self._clear()
            raise ValueError('source_frame must increase globally')
        return int(source_frame)

    @staticmethod
    def _point(observation):
        x, y = (_number(observation.get(key)) for key in ('x', 'y'))
        if x is None or y is None or x < 0 or y < 0:
            return None
        # The box is optional. A supplied malformed box cannot supply evidence.
        if observation.get('bbox') is not None:
            box = _box(observation['bbox'])
            if box is None or not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                return None
        return x, y

    @staticmethod
    def _head(point, player_rows):
        counts, matches = {}, []
        for row in player_rows:
            if not isinstance(row, Mapping):
                continue
            track = row.get('track_id')
            if _track_id(track):
                counts[track] = counts.get(track, 0) + 1
            box = _box(tuple(row.get(key) for key in ('x1', 'y1', 'x2', 'y2')))
            if box is None:
                continue
            x1, y1, x2, y2 = box
            relative = ((point[0] - x1) / (x2 - x1),
                        (point[1] - y1) / (y2 - y1))
            if (_at_most(.25, relative[0]) and _at_most(relative[0], .75)
                    and 0. <= relative[1] and _at_most(relative[1], .18)):
                matches.append((track, relative))
        if not matches:
            return None, 'no_current_valid_head_match'
        if len(matches) != 1:
            return None, 'ambiguous_current_head_matches'
        track, relative = matches[0]
        if not _track_id(track):
            return None, 'current_head_track_id_invalid'
        if counts[track] != 1:
            return None, 'duplicate_current_track_id'
        return (track, relative), None

    def update(self, source_frame, observation, player_rows, cut=False):
        source_frame = self._validate_frame(source_frame)
        if not isinstance(observation, Mapping):
            self._clear()
            raise TypeError('observation must be a mapping')
        gap = (self._last_source_frame is not None and
               source_frame != self._last_source_frame + 1)
        self._last_source_frame = source_frame
        if cut or gap:
            self._clear()
        result = dict(observation)
        self.last = {
            'version': HEAD_ATTACHMENT_PROFILE['version'],
            'research_only': True,
            'applied': False,
            'source_frame': source_frame,
            'required_observations': self.required_observations,
            'consecutive_head_observations': 0,
            'history_cleared_by_cut': bool(cut),
            'history_cleared_by_source_gap': gap,
        }
        if observation.get('state') != 'observed':
            self._clear()
            self.last['reason'] = 'preserve_nonobserved_baseline'
            return result
        point = self._point(observation)
        if point is None:
            self._clear()
            self.last['reason'] = 'preserve_invalid_ball_geometry'
            return result
        match, reason = self._head(point, () if player_rows is None else player_rows)
        if match is None:
            self._clear()
            self.last['reason'] = reason
            return result
        track, relative = match
        if track != self._track:
            self._clear()
            self._track = track
        self._history.append((source_frame, *relative))
        xs = [row[1] for row in self._history]
        ys = [row[2] for row in self._history]
        x_spread, y_spread = max(xs) - min(xs), max(ys) - min(ys)
        self.last.update(
            track_id=track, relative_x=relative[0], relative_y=relative[1],
            consecutive_head_observations=len(self._history),
            window_start_source_frame=self._history[0][0],
            window_end_source_frame=source_frame,
            relative_x_spread=x_spread, relative_y_spread=y_spread)
        if len(self._history) < self.required_observations:
            self.last['reason'] = 'consecutive_head_window_incomplete'
        elif not _at_most(x_spread, .10) or not _at_most(y_spread, .08):
            self.last['reason'] = 'relative_point_movement_exceeds_spread'
        else:
            self.last.update(applied=True, reason='persistent_head_attachment_suspect')
            audit = {key: deepcopy(observation.get(key)) for key in
                     ('state', 'x', 'y', 'confidence', 'bbox')}
            result.update(state='unknown', x=None, y=None, confidence=None, bbox=None,
                          head_attachment_filter=dict(self.last),
                          head_attachment_audit=audit)
        return result
