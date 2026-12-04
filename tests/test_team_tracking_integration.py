"""Pipeline contract tests with deterministic detector rows and in-memory video I/O."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from vision import team_tracking


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values

    def tolist(self):
        return self.values.tolist()

    def int(self):
        return Tensor(self.values.astype(int))


def detection(identity=7, x=20):
    return ((x, 10, x+40, 110), .85, identity)


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    source, model, config = tmp_path/'source.mp4',tmp_path/'model.pt',tmp_path/'tracker.yaml'
    source.write_bytes(b'deterministic in-memory video source')
    model.write_bytes(b'deterministic detector model')
    config.write_text('tracker_type: botsort\n',encoding='utf-8')

    def install(sequence, images=None):
        images = images if images is not None else [np.full((160,240,3),(40,130,40),dtype=np.uint8) for _ in sequence]
        state = SimpleNamespace(written=[],capture_released=False,writer_released=False,native_resets=0)

        class Capture:
            def __init__(self, path):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return {team_tracking.cv2.CAP_PROP_FPS:25.,team_tracking.cv2.CAP_PROP_FRAME_WIDTH:240,
                        team_tracking.cv2.CAP_PROP_FRAME_HEIGHT:160}.get(prop,0)

            def set(self, prop, value):
                self.index = int(value)
                return True

            def read(self):
                if self.index >= len(images):
                    return False,None
                frame = images[self.index].copy()
                self.index += 1
                return True,frame

            def release(self):
                state.capture_released = True

        class Writer:
            def __init__(self, *args):
                pass

            def isOpened(self):
                return True

            def write(self, frame):
                state.written.append(frame.copy())

            def release(self):
                state.writer_released = True

        class NativeTracker:
            def reset(self):
                state.native_resets += 1

        class Detector:
            def __init__(self, path):
                self.index = 0
                self.predictor = SimpleNamespace(trackers=[NativeTracker()])

            def track(self, frame, **kwargs):
                measured = sequence[self.index]
                self.index += 1
                if not measured:
                    boxes = None
                else:
                    boxes = SimpleNamespace(xyxy=Tensor([r[0] for r in measured]),
                                            conf=Tensor([r[1] for r in measured]),
                                            id=Tensor([r[2] for r in measured]))
                return [SimpleNamespace(boxes=boxes)]

        monkeypatch.setattr(team_tracking.cv2,'VideoCapture',Capture)
        monkeypatch.setattr(team_tracking.cv2,'VideoWriter',Writer)
        monkeypatch.setattr(team_tracking.cv2,'imwrite',lambda *args: True)
        monkeypatch.setattr(team_tracking,'YOLO',Detector)
        monkeypatch.setattr(team_tracking,'build_tracker_config',lambda *args: str(config))
        monkeypatch.setattr(team_tracking,'shirt_features',lambda *args: dict(blue=1.,white=0.,yellow=0.,red=0.))
        return state

    return SimpleNamespace(install=install,source=source,model=model,root=tmp_path)


def test_identity_stitching_keeps_team_history_and_never_emits_missing_measurement(runtime):
    sequence = [[detection()] for _ in range(5)]+[[],[detection(19)]]
    state = runtime.install(sequence)
    tracked,summary = team_tracking.run(runtime.source,runtime.root/'stitched',runtime.model,
                                       max_frames=7,identity_stitch=True)
    assert tracked.source_frame.tolist() == [0,1,2,3,4,6]
    assert len(tracked) == sum(map(len,sequence))
    assert tracked[['x1','y1','x2','y2']].values.tolist() == [[20,10,60,110]]*6
    assert tracked.iloc[-1].native_track_id == '0:19'
    assert tracked.iloc[-1].track_id == '0:7'
    assert tracked.iloc[-1].team == 'team_a'
    assert summary['identity_algorithm_summary']['stitch_count'] == 1
    assert summary['identity_algorithm_summary']['frames_processed'] == 7
    assert len(state.written) == 7
    assert state.capture_released and state.writer_released


def test_default_off_retains_native_birth_and_new_team_initialization(runtime):
    sequence = [[detection()] for _ in range(5)]+[[detection(19)]]
    state = runtime.install(sequence)
    tracked,summary = team_tracking.run(runtime.source,runtime.root/'default',runtime.model,max_frames=6)
    assert tracked.track_id.tolist() == ['0:7']*5+['0:19']
    assert tracked.iloc[-1].team == 'unknown'
    assert 'native_track_id' not in tracked.columns
    assert not summary['identity_stitch'] and not summary['pitch_filter']
    assert summary['native_detections'] == summary['all_detections'] == 6
    assert summary['pitch_excluded_detections'] == summary['pitch_bypass_frames'] == 0
    assert not (runtime.root/'default'/'excluded_people.csv').exists()
    assert len(state.written) == 6


def test_scene_cut_resets_native_and_team_identity_histories(runtime):
    sequence = [[detection()] for _ in range(6)]
    images = [np.full((160,240,3),(40,130,40),dtype=np.uint8) for _ in range(5)]
    images.append(np.full((160,240,3),(20,20,180),dtype=np.uint8))
    state = runtime.install(sequence,images)
    tracked,summary = team_tracking.run(runtime.source,runtime.root/'cut',runtime.model,
                                       max_frames=6,identity_stitch=True)
    assert summary['scene_cuts'] == [5]
    assert tracked.iloc[-1].track_id == tracked.iloc[-1].native_track_id == '1:7'
    assert tracked.iloc[-1].team == 'unknown'
    assert state.native_resets == 1
    assert summary['identity_algorithm_summary']['reset_count'] == 1
    assert summary['identity_algorithm_summary']['stitch_count'] == 0


def test_pitch_filter_audits_rejections_bypasses_and_empty_frames(runtime,monkeypatch):
    from vision import person_pitch

    sequence = [[detection(7),detection(9,140)],[detection(7),detection(9,140)],[]]
    state = runtime.install(sequence)
    calls = []

    def filter_people(image,rows):
        calls.append(rows)
        if len(calls) == 1:
            rejected = dict(rows[1],rejection_reason='outside_pitch_neighborhood')
            return rows[:1],[rejected],dict(bypass=False)
        return rows,[],dict(bypass=len(calls)==2)

    monkeypatch.setattr(person_pitch,'filter_people',filter_people)
    tracked,summary = team_tracking.run(runtime.source,runtime.root/'pitch',runtime.model,
                                       max_frames=3,identity_stitch=True,pitch_filter=True)
    excluded = pd.read_csv(runtime.root/'pitch'/'excluded_people.csv')
    assert len(calls) == 3 and calls[-1] == []
    assert len(tracked) == 3 and len(excluded) == 1
    assert summary['native_detections'] == 4
    assert summary['pitch_excluded_detections'] == 1
    assert summary['pitch_bypass_frames'] == 1
    assert excluded.iloc[0].native_track_id == '0:9'
    assert excluded.iloc[0].rejection_reason == 'outside_pitch_neighborhood'
    assert 'team' in calls[0][0]  # filtering receives the final causal team vote
    assert sorted(tracked[['x1','y1','x2','y2']].values.tolist()+excluded[['x1','y1','x2','y2']].values.tolist()) == sorted([list(r[0]) for frame in sequence for r in frame])
    assert len(state.written) == 3
