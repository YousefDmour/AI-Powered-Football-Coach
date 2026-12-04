"""Conservative causal stitching of new native IDs using mature flow evidence.

Existing native identities are retained. Flow can only reconnect a newly seen
native ID to an absent immediately preceding identity, never rewrite boxes or
change the identity of an already established native track during a crossing.
"""
from collections import defaultdict
from collections.abc import Mapping
import math
import numbers

import numpy as np


def _frame(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError('Frame numbers must be nonnegative integers')
    return int(value)


def _identity(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('Boolean track IDs are invalid')
    if isinstance(value, numbers.Real):
        if not math.isfinite(float(value)):
            return None
        return str(int(value)) if float(value).is_integer() else str(value)
    raise ValueError('Track IDs must be strings, finite numbers, or missing')


def _rows(rows, frame_number):
    result = list(rows)
    seen = set()
    boxes = []
    for row in result:
        if not isinstance(row, Mapping):
            raise ValueError('Tracking rows must be dictionaries')
        if 'source_frame' in row and _frame(row['source_frame']) != frame_number:
            raise ValueError('Row source_frame differs from update frame')
        try:
            box = tuple(float(row[key]) for key in ('x1', 'y1', 'x2', 'y2'))
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError('Rows require finite positive boxes') from error
        if not all(math.isfinite(n) for n in box) or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('Rows require finite positive boxes')
        identity = _identity(row.get('track_id'))
        if identity is not None:
            if identity in seen:
                raise ValueError('Duplicate track ID within one frame')
            seen.add(identity)
        boxes.append(box)
    return result, boxes


class NativeFlowStitcher:
    """Stitch only new native IDs using >=3 immediately preceding flow matches.

    ``update_rows`` accepts aligned native and pure-flow current detections.
    Output copies native rows and changes only ``track_id``. Counters
    ``stitch_events`` and ``splits`` are cumulative across scene resets.
    """

    def __init__(self, history=3):
        if isinstance(history, bool) or not isinstance(history, numbers.Integral) or history < 3:
            raise ValueError('history must be an integer of at least three')
        self.history = int(history)
        self.last_frame = None
        self.native_to_canonical = {}
        self.native_order = {}
        self.flow_history = {}
        self.stitch_events = 0
        self.splits = 0
        self._order = 0
        self._unique = 0
        self._segment = 0

    def _reset(self):
        self.native_to_canonical.clear()
        self.native_order.clear()
        self.flow_history.clear()
        self._segment += 1

    def _split_identity(self, native, reserved, current_native):
        if native not in reserved:
            return native
        while True:
            self._unique += 1
            candidate = f'stitch_split:{self._segment}:{self._unique}'
            if candidate not in reserved and candidate not in current_native:
                return candidate

    def update_rows(self, frame_number, native_rows, flow_rows, cut=False):
        frame_number = _frame(frame_number)
        if self.last_frame is not None and frame_number <= self.last_frame:
            raise ValueError('Frames must strictly increase')
        native_rows, native_boxes = _rows(native_rows, frame_number)
        flow_rows, flow_boxes = _rows(flow_rows, frame_number)
        if len(native_rows) != len(flow_rows) or native_boxes != flow_boxes:
            raise ValueError('Native and flow rows must have identical measured boxes and order')
        if cut or (self.last_frame is not None and frame_number != self.last_frame+1):
            self._reset()
        current = {_identity(row.get('track_id')) for row in native_rows}
        current.discard(None)
        old = set(self.native_to_canonical)
        reserved = set()

        # Reserve existing canonical owners first, then resolve alias returns.
        groups = defaultdict(list)
        for native in current & old:
            groups[self.native_to_canonical[native]].append(native)
        losers = []
        for canonical, natives in groups.items():
            natives.sort(key=lambda n: (n != canonical, self.native_order[n]))
            reserved.add(canonical)
            losers.extend(natives[1:])
        for native in sorted(losers, key=lambda n: self.native_order[n]):
            canonical = self._split_identity(native, reserved, current)
            self.native_to_canonical[native] = canonical
            reserved.add(canonical)
            self.splits += 1

        for row, flow_row in zip(native_rows, flow_rows):
            native = _identity(row.get('track_id'))
            if native is None or native in old:
                continue
            flow = _identity(flow_row.get('track_id'))
            preceding = self.flow_history.get(flow) if flow is not None else None
            eligible = (preceding is not None and preceding['frame'] == frame_number-1
                        and preceding['streak'] >= self.history
                        and preceding['native'] not in current
                        and preceding['canonical'] not in reserved)
            canonical = preceding['canonical'] if eligible else native
            if canonical in reserved:
                canonical = self._split_identity(native, reserved, current)
                self.splits += 1
            if eligible:
                self.stitch_events += 1
            self.native_to_canonical[native] = canonical
            self.native_order[native] = self._order
            self._order += 1
            reserved.add(canonical)

        result = []
        updated_history = {}
        emitted = set()
        for row, flow_row in zip(native_rows, flow_rows):
            native = _identity(row.get('track_id'))
            copied = dict(row)
            canonical = self.native_to_canonical[native] if native is not None else None
            # Keep the original native ID representation when no alias exists.
            copied['track_id'] = row.get('track_id') if canonical == native and native is not None else canonical
            if canonical is not None:
                if canonical in emitted:
                    raise AssertionError('Stitching emitted duplicate current identities')
                emitted.add(canonical)
            result.append(copied)
            flow = _identity(flow_row.get('track_id'))
            if flow is None or native is None:
                continue
            before = self.flow_history.get(flow)
            continuing = (before is not None and before['frame'] == frame_number-1
                          and before['native'] == native and before['canonical'] == canonical)
            updated_history[flow] = dict(native=native, canonical=canonical,
                                        streak=before['streak']+1 if continuing else 1,
                                        frame=frame_number)
        self.flow_history = updated_history
        self.last_frame = frame_number
        return result
