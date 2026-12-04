"""Optional measured 019 fallback that preserves the accepted ball stream.

Importing this module does not import Torch/Ultralytics or initialize a device.
The caller supplies measured source pixels and people; no reference positions or
projected ball positions are accepted. Existing observed baseline rows retain
all fields and their original object unchanged.
"""
from collections.abc import Mapping
import copy
import hashlib
from numbers import Integral
from pathlib import Path

from vision.ball_fusion import DemandBallFusion
from vision.ball_tracking import CrossScaleAssociation, outside_people, recover_closeup


def _load_detector(path):
    from ultralytics import YOLO
    return YOLO(str(path))


def _detect(*args, **kwargs):
    # Delayed import avoids importing the host's detector/GPU runtime at startup.
    from vision.track_ball import detect
    return detect(*args, **kwargs)


class AdditionalBallRecovery:
    """Use a third measured detector only on baseline-unobserved frames.

    ``last['candidates']`` describes an emitted current measurement. Full actual
    measurement records, including deferred past-frame work, are in
    ``measurements``. Counts measure calls, not an integrated processing rate.
    """
    def __init__(self, model, imgsz=960, recover_closeups=True):
        if isinstance(imgsz, bool) or not isinstance(imgsz, Integral) or imgsz != 960:
            raise ValueError('Additional recovery requires the evaluated 960/1280 scales')
        if not isinstance(recover_closeups, bool):
            raise ValueError('recover_closeups must be boolean')
        self.model_path = Path(model).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError('Additional recovery requires an existing local ball checkpoint')
        with self.model_path.open('rb') as stream:
            self.model_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        self.detector = _load_detector(self.model_path)
        names = self.detector.names
        if not isinstance(names, Mapping) or str(names.get(0, '')).lower() not in {'ball', 'sports ball'}:
            raise ValueError('Additional checkpoint class 0 must be ball or sports ball')
        self.imgsz = int(imgsz)
        self.recover_closeups = recover_closeups
        self.association = CrossScaleAssociation()
        self.measurements = []
        self.measurement_count = 0
        self.added_frames = []
        self.reset_count = 0
        self._by_frame = {}
        self._input_frame = None
        self.last = {}
        self.demand = DemandBallFusion(self._measure, self._reset_measurement)

    def _reset_measurement(self):
        self.association.reset()
        self._by_frame.clear()
        self.reset_count += 1

    def reset(self):
        """Clear causal support while retaining cumulative audit records."""
        self._reset_measurement()
        self.demand = DemandBallFusion(self._measure, self._reset_measurement)
        self._input_frame = None
        self.last = {}

    def _measure(self, frame, image, people):
        if self._input_frame is None or frame > self._input_frame:
            raise ValueError('Additional recovery cannot measure a future source frame')
        scales, closeups = [], [[], []]
        for resolution, large in zip((self.imgsz, 1280), closeups):
            candidates = _detect(self.detector, image, imgsz=resolution, ball_class=0,
                                 closeups=large if self.recover_closeups else None, edge_guard=True)
            for candidate in candidates:
                candidate['near_person'] = not outside_people(candidate['bbox'], people)
            scales.append(candidates)
        observation = self.association.update(*scales)
        if self.recover_closeups and observation['state'] != 'observed':
            observation = recover_closeup(*closeups) or observation
        if observation['origin'] == 'closeup_cross_scale':
            selected = [dict(bbox=observation['bbox'], confidence=observation['confidence'])]
        else:
            selected = scales[1] if observation['origin'] == 'large_input' else scales[0]
        self.measurement_count += 1
        record = copy.deepcopy(dict(source_frame=frame, emitted_at_frame=self._input_frame,
            deferred_history=frame < self._input_frame, measurement_index=self.measurement_count,
            primary_scale=scales[0], secondary_scale=scales[1],
            closeup_primary=closeups[0], closeup_secondary=closeups[1],
            selected_candidates=selected, observation=observation))
        self.measurements.append(record)
        self._by_frame[frame] = record
        for old in list(self._by_frame):
            if old < self._input_frame-5:
                del self._by_frame[old]
        return observation

    def update(self, frame, baseline, image, people, cut=False):
        if isinstance(frame, bool) or not isinstance(frame, Integral) or frame < 0:
            raise ValueError('Source frame must be a nonnegative integer')
        if not isinstance(baseline, dict):
            raise ValueError('Baseline observation must be a dictionary')
        if not isinstance(cut, bool):
            raise ValueError('cut must be boolean')
        frame = int(frame)
        self._input_frame = frame
        # Always advance the buffer, including long stretches of accepted input.
        # DemandBallFusion rewrites primary origin; that rewritten row is NEVER
        # propagated for an existing observation or an unsuccessful fallback.
        auxiliary = self.demand.update(frame, baseline, image, people, cut=cut)
        record = self._by_frame.get(frame)
        added = baseline.get('state') != 'observed' and auxiliary.get('state') == 'observed'
        if added:
            if record is None or record['source_frame'] != frame or record['observation']['state'] != 'observed':
                raise AssertionError('Additional output lacks a current measured source record')
            if any(auxiliary[key] != record['observation'][key] for key in ('x', 'y', 'bbox', 'confidence')):
                raise AssertionError('Additional output differs from its current measurement')
            result = {**baseline, **auxiliary, 'origin': 'additional_recovery_019', 'model_disagreement': False}
            self.added_frames.append(frame)
        else:
            result = baseline
        self.last = dict(source_frame=frame, added=added,
            candidates=copy.deepcopy(record['selected_candidates']) if added else [],
            measurement=copy.deepcopy(record), output_origin=result.get('origin'),
            measurement_count=self.measurement_count)
        return result

    def metadata(self):
        return dict(model=str(self.model_path), model_sha256=self.model_sha256,
            imgsz=self.imgsz, scales=[self.imgsz,1280], recover_closeups=self.recover_closeups,
            scheduling='demand_six_source_frame_history', measurement_count=self.measurement_count,
            detector_predict_calls=2*self.measurement_count,
            unique_measured_source_frames=len({row['source_frame'] for row in self.measurements}),
            deferred_history_measurements=sum(row['deferred_history'] for row in self.measurements),
            added_frame_count=len(self.added_frames), added_frames=list(self.added_frames),
            reset_count=self.reset_count, baseline_observed_fields_preserved=True,
            fusion=dict(confidence=.2, confirmations=3, maximum_source_step=85),
            limits='Current measured 019 fallback only; no projected or retroactively emitted positions. Counts are not integrated runtime or accuracy measurements.')
