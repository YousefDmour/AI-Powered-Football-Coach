"""Conservative causal stitching of newly born native person track IDs.

Only native births can acquire an old anonymous ID. Measured rows are copied
without changing coordinates, order, count, confidence, or shirt evidence.
Velocity projects a search box only; missing detections never emit predictions.
"""
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from numbers import Integral, Real
from statistics import median


def _identity(value):
    if value is None or (isinstance(value, Real) and not isinstance(value, bool) and math.isnan(value)):
        return None
    if isinstance(value, str) and value.strip().lower() in ('', 'none', 'null', 'nan'):
        return None
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise ValueError('track_id must be a nonempty string or integer')
    key = str(value).strip()
    if not key:
        raise ValueError('track_id must be a nonempty string or integer')
    return key


def _box(row):
    try:
        box = tuple(float(row[key]) for key in ('x1', 'y1', 'x2', 'y2'))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError('Person boxes require finite numeric coordinates') from error
    if (not all(math.isfinite(value) for value in box)
            or box[2] <= box[0] or box[3] <= box[1]):
        raise ValueError('Person boxes require finite positive width and height')
    width, height = box[2] - box[0], box[3] - box[1]
    if not math.isfinite(width * height) or not math.isfinite(width + height):
        raise ValueError('Person boxes require finite width, height and area')
    return box


def _probability(value):
    if isinstance(value, bool):
        return 0.
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.
    return number if math.isfinite(number) and 0 <= number <= 1 else 0.


def _center(box):
    return (box[0] + (box[2] - box[0]) / 2, box[1] + (box[3] - box[1]) / 2)


def _geometry(first, second):
    height = first[3] - first[1]
    intersection = (max(0., min(first[2], second[2]) - max(first[0], second[0]))
                    * max(0., min(first[3], second[3]) - max(first[1], second[1])))
    area_first = (first[2] - first[0]) * height
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    overlap = intersection / (area_first + area_second - intersection)
    a, b = _center(first), _center(second)
    distance = math.hypot(a[0] - b[0], a[1] - b[1]) / height
    return overlap, distance, (second[3] - second[1]) / height


@dataclass
class _History:
    count: int = 0
    measurements: deque = field(default_factory=lambda: deque(maxlen=4))
    team: str | None = None
    support: float = 0.

    def add(self, frame, box, row):
        self.count += 1
        self.measurements.append((frame, box))
        self.team = row.get('raw_team')
        self.support = _probability(row.get('shirt_support', 0))

    @property
    def last_frame(self):
        return self.measurements[-1][0]

    def project(self, frame):
        values = list(self.measurements)
        velocities = []
        for (previous_frame, previous), (current_frame, current) in zip(values, values[1:]):
            before, after = _center(previous), _center(current)
            elapsed = current_frame - previous_frame
            velocities.append(((after[0] - before[0]) / elapsed,
                               (after[1] - before[1]) / elapsed))
        vx = median(value[0] for value in velocities) if velocities else 0.
        vy = median(value[1] for value in velocities) if velocities else 0.
        last_frame, box = values[-1]
        height = box[3] - box[1]
        magnitude = math.hypot(vx, vy)
        if magnitude > height:
            vx *= height / magnitude
            vy *= height / magnitude
        elapsed = frame - last_frame
        return (box[0] + vx * elapsed, box[1] + vy * elapsed,
                box[2] + vx * elapsed, box[3] + vy * elapsed)


class VelocityPlayerStitcher:
    """Freeze native IDs except for unambiguous short-gap native births.

    State is causal: only prior measured boxes, native IDs and raw shirt evidence
    participate. Four boxes per active native track are retained for the median
    of its last three measured center velocities. Geometry expires after .4 s;
    small ID/alias registries remain for the shot so a returning ID cannot be
    treated as a new birth. Cuts and frame discontinuities clear these registries.
    ``events`` records scalar-only stitch, collision split and reset decisions.
    """

    def __init__(self, fps):
        if (isinstance(fps, bool) or not isinstance(fps, Real)
                or not math.isfinite(fps) or fps <= 0):
            raise ValueError('fps must be finite and positive')
        self.fps = float(fps)
        self.max_gap_frames = max(1, round(self.fps * .4))
        self.last_frame = None
        self.segment = 0
        self.events = []
        self.stitch_count = 0
        self.split_count = 0
        self.reset_count = 0
        self.frames_processed = 0
        self.measurement_count = 0
        self._history = {}
        self._seen_native = set()
        self._aliases = {}
        self._first_seen = {}
        self._next_split = 0

    def _reset(self, frame, reason):
        self._history.clear()
        self._seen_native.clear()
        self._aliases.clear()
        self._first_seen.clear()
        self.segment += 1
        self._next_split = 0
        self.reset_count += 1
        self.events.append(dict(kind='reset', frame=frame, segment=self.segment, reason=reason))

    def _new_split(self, occupied):
        while True:
            self._next_split += 1
            value = f'stitch{self.segment}:split{self._next_split}'
            if value not in occupied and value not in self._seen_native:
                return value

    def _resolve_collisions(self, frame, rows, natives):
        output = [self._aliases[native] if native is not None else rows[index].get('track_id')
                  for index, native in enumerate(natives)]
        groups = {}
        for index, identifier in enumerate(output):
            if natives[index] is None:
                continue
            groups.setdefault(_identity(identifier), []).append(index)
        occupied = set(groups) | {native for native in natives if native is not None} | {_identity(value) for value in self._aliases.values()}
        for canonical, indices in groups.items():
            if len(indices) < 2:
                continue
            # A returning original native owner keeps its ID; otherwise preserve
            # the oldest alias. Row order breaks ties for duplicate native rows.
            keeper = min(indices, key=lambda index: (
                natives[index] != canonical, self._first_seen[natives[index]], index))
            kept_native = natives[keeper]
            for index in indices:
                if index == keeper:
                    continue
                native = natives[index]
                split = self._new_split(occupied)
                occupied.add(split)
                output[index] = split
                if native != kept_native:
                    self._aliases[native] = split
                self.split_count += 1
                self.events.append(dict(kind='split', frame=frame, segment=self.segment,
                                        native_id=native, canonical_before=canonical,
                                        canonical_id=split, kept_native_id=kept_native,
                                        reason='canonical_collision'))
        return output

    def update(self, frame_number, rows, cut=False):
        if (isinstance(frame_number, bool) or not isinstance(frame_number, Integral)
                or frame_number < 0):
            raise ValueError('frame_number must be a nonnegative integer')
        frame = int(frame_number)
        if self.last_frame is not None and frame <= self.last_frame:
            raise ValueError('Frame numbers must strictly increase')
        if not isinstance(cut, bool):
            raise ValueError('cut must be a boolean')
        copied, boxes, natives = [], [], []
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValueError('Rows must be mappings')
            current = dict(row)
            box = _box(current)
            native = _identity(current.get('track_id'))
            if 'source_frame' in current:
                try:
                    source = float(current['source_frame'])
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError('Row source frame must match frame_number') from error
                if (isinstance(current['source_frame'], bool) or not math.isfinite(source)
                        or source != frame):
                    raise ValueError('Row source frame must match frame_number')
            copied.append(current)
            boxes.append(box)
            natives.append(native)
        # Validate the complete batch before touching association state.
        if cut or (self.last_frame is not None and frame != self.last_frame + 1):
            self._reset(frame, 'cut' if cut else 'frame_discontinuity')
        self._history = {native: history for native, history in self._history.items()
                         if frame - history.last_frame <= self.max_gap_frames}
        present = {native for native in natives if native is not None}
        births = present - self._seen_native
        primary = {}
        for index, native in enumerate(natives):
            if native is None:
                continue
            primary.setdefault(native, index)
            if native not in self._aliases:
                self._aliases[native] = copied[index]['track_id']
                self._first_seen[native] = (frame, index)
        output = self._resolve_collisions(frame, copied, natives)
        occupied = {_identity(output[index]) for index, native in enumerate(natives)
                    if native is not None and native not in births}
        claimed = set()
        for index, (row, native, box) in enumerate(zip(copied, natives, boxes)):
            confidence = _probability(row.get('detection_confidence', 0))
            if native not in births or primary[native] != index or confidence < .4:
                continue
            candidates = {}
            for old, history in self._history.items():
                canonical = self._aliases[old]
                key = _identity(canonical)
                if old in present or key in occupied or key in claimed or history.count < 5:
                    continue
                age = frame - history.last_frame
                if not 1 <= age <= self.max_gap_frames:
                    continue
                if (history.team in ('team_a', 'team_b')
                        and row.get('raw_team') in ('team_a', 'team_b')
                        and history.team != row['raw_team']
                        and min(history.support, _probability(row.get('shirt_support', 0))) >= .6):
                    continue
                overlap, distance, ratio = _geometry(history.project(frame), box)
                if not (.5 <= ratio <= 2 and overlap >= .2 and distance <= .3):
                    continue
                cost = .65 * (1 - overlap) + .35 * distance
                candidate = (cost, old, canonical, age, overlap, distance, ratio, history.count)
                # Multiple absent aliases of the same canonical person represent
                # one candidate. Retain its best measured trajectory.
                previous = candidates.get(key)
                if previous is None or (cost, old) < (previous[0], previous[1]):
                    candidates[key] = candidate
            ordered = sorted(candidates.values(), key=lambda value: (value[0], value[1]))
            if not ordered:
                continue
            margin = ordered[1][0] - ordered[0][0] if len(ordered) > 1 else None
            if margin is not None and margin < .1:
                continue
            cost, old, canonical, age, overlap, distance, ratio, count = ordered[0]
            self._aliases[native] = canonical
            output[index] = canonical
            claimed.add(_identity(canonical))
            self.stitch_count += 1
            self.events.append(dict(kind='stitch', frame=frame, segment=self.segment,
                                    native_id=native, previous_native_id=old,
                                    canonical_id=canonical, gap_frames=age,
                                    history_observations=count, birth_confidence=confidence,
                                    projected_iou=overlap, center_distance_height=distance,
                                    height_ratio=ratio, cost=cost, runner_up_margin=margin))
        # A duplicate native row is a separate measured box, not a second update
        # to that native trajectory (which would create a zero-time velocity).
        for native, index in primary.items():
            history = self._history.setdefault(native, _History())
            history.add(frame, boxes[index], copied[index])
        for index, identifier in enumerate(output):
            if 'track_id' in copied[index] or natives[index] is not None:
                copied[index]['track_id'] = identifier
        self._seen_native.update(present)
        self.last_frame = frame
        self.frames_processed += 1
        self.measurement_count += len(copied)
        return copied

    def summary(self):
        return dict(fps=self.fps, max_gap_frames=self.max_gap_frames,
                    stitch_count=self.stitch_count, split_count=self.split_count,
                    reset_count=self.reset_count, frames_processed=self.frames_processed,
                    measurement_count=self.measurement_count, segment=self.segment,
                    active_histories=len(self._history), seen_native_count=len(self._seen_native),
                    limits='Native birth stitching only; measured boxes only; no player identity recognition')
