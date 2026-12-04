"""Invariance and current-frame provenance checks for detached027 telemetry.

Fake detections exercise observation only; these are not football accuracy tests.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.ball import capture_candidate_flow027 as flow


def frame_digest(frame):
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


@pytest.fixture
def capture_fixture(tmp_path):
    checkpoint = tmp_path / 'primary.pt'
    checkpoint.write_bytes(b'pinned fake primary checkpoint')
    frames = [np.full((8, 12, 3), value, dtype=np.uint8) for value in (17, 59, 103)]
    index = {frame_digest(frame): number for number, frame in zip((4, 5, 6), frames)}
    record = dict(path=str(checkpoint.resolve()),
                  sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), role='primary')
    detector = SimpleNamespace(ckpt_path=str(checkpoint), predictor=SimpleNamespace(model=SimpleNamespace(device='cuda:0')))
    return checkpoint, frames, index, {str(checkpoint.resolve()): record}, detector


def fake_module(original):
    return SimpleNamespace(detect=original, inference_device=lambda detector: 'cuda:0')


def test_detect_return_identity_arguments_and_restore(capture_fixture):
    checkpoint, frames, index, records, detector = capture_fixture
    expected = [dict(bbox=[2, 3, 5, 6], confidence=.7)]
    seen = []

    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        seen.append((detector, frame, crop, imgsz, ball_class, closeups, off_pitch, edge_guard))
        raw_candidates.append(dict(bbox=[2, 3, 5, 6], confidence=.7, imgsz=imgsz))
        return expected

    module = fake_module(original)
    closeups, off_pitch = [], []
    with flow.DetectCapture(module, index, records) as capture:
        result = module.detect(detector, frames[0], (1, 1, 8, 7), 960, 0, closeups, off_pitch, True)
        assert result is expected
        assert seen == [(detector, frames[0], (1, 1, 8, 7), 960, 0, closeups, off_pitch, True)]
        assert len(capture.calls) == 1
        assert capture.calls[0]['source_frame'] == 4
    assert module.detect is original
    assert checkpoint.read_bytes() == b'pinned fake primary checkpoint'


def test_caller_raw_and_side_channel_lists_keep_identity_and_prefix(capture_fixture):
    _, frames, index, records, detector = capture_fixture
    raw = [dict(existing='raw prefix')]
    closeups = [dict(existing='closeup prefix')]
    off_pitch = [dict(existing='off-pitch prefix')]
    incoming = (raw, closeups, off_pitch)
    regular = [dict(bbox=[1, 2, 4, 5], confidence=.6)]
    addition = dict(bbox=[2, 2, 5, 5], confidence=.8, imgsz=1280)

    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        assert raw_candidates is incoming[0]
        assert closeups is incoming[1]
        assert off_pitch is incoming[2]
        assert raw_candidates == [dict(existing='raw prefix')]
        raw_candidates.append(deepcopy(addition))
        closeups.append(dict(channel='closeup'))
        off_pitch.append(dict(channel='off-pitch'))
        return regular

    module = fake_module(original)
    with flow.DetectCapture(module, index, records) as capture:
        result = module.detect(detector, frames[0], closeups=closeups, off_pitch=off_pitch, raw_candidates=raw)
        assert result is regular
    assert raw == [dict(existing='raw prefix'), addition]
    assert closeups == [dict(existing='closeup prefix'), dict(channel='closeup')]
    assert off_pitch == [dict(existing='off-pitch prefix'), dict(channel='off-pitch')]
    assert len(capture.calls) == 1


def test_two_scales_and_deferred_frame_keep_exact_source_mapping(capture_fixture):
    checkpoint, frames, index, records, detector = capture_fixture
    fusion_path = checkpoint.with_name('fusion.pt')
    fusion_path.write_bytes(b'pinned fake fusion')
    records[str(fusion_path.resolve())] = dict(path=str(fusion_path.resolve()),
        sha256=hashlib.sha256(fusion_path.read_bytes()).hexdigest(), role='fusion')
    fusion = SimpleNamespace(ckpt_path=str(fusion_path))

    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        raw_candidates.append(dict(bbox=[1, 2, 3, 4], confidence=.2, imgsz=imgsz))
        return []

    module = fake_module(original)
    with flow.DetectCapture(module, index, records) as capture:
        module.detect(detector, frames[0], imgsz=960)
        module.detect(detector, frames[0].copy(), imgsz=1280)
        module.detect(detector, frames[2], imgsz=960)
        module.detect(fusion, frames[1], imgsz=1280)
    assert [call['source_frame'] for call in capture.calls] == [4, 4, 6, 5]
    assert [call['imgsz'] for call in capture.calls] == [960, 1280, 960, 1280]
    assert [call['emitted_at_frame'] for call in capture.calls] == [4, 4, 6, 6]
    assert [call['deferred_history'] for call in capture.calls] == [False, False, False, True]


def test_unknown_current_pixels_reject_before_detector(capture_fixture):
    _, frames, index, records, detector = capture_fixture
    invoked = []

    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        invoked.append(True)
        return []

    module = fake_module(original)
    with pytest.raises(ValueError):
        with flow.DetectCapture(module, index, records):
            module.detect(detector, np.zeros_like(frames[0]))
    assert not invoked
    assert module.detect is original


def test_bad_checkpoint_binding_rejects_before_detector(capture_fixture):
    checkpoint, frames, index, records, detector = capture_fixture
    checkpoint.write_bytes(b'changed checkpoint')
    invoked = []

    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        invoked.append(True)
        return []

    module = fake_module(original)
    with pytest.raises(ValueError):
        with flow.DetectCapture(module, index, records):
            module.detect(detector, frames[0])
    assert not invoked
    assert module.detect is original


def test_unregistered_detector_rejects_before_detector(capture_fixture, tmp_path):
    _, frames, index, records, _ = capture_fixture
    other = tmp_path / 'other.pt'
    other.write_bytes(b'unregistered')
    detector = SimpleNamespace(ckpt_path=str(other))
    invoked = []

    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        invoked.append(True)
        return []

    module = fake_module(original)
    with pytest.raises(ValueError):
        with flow.DetectCapture(module, index, records):
            module.detect(detector, frames[0])
    assert not invoked
    assert module.detect is original


def test_original_exception_restores_module(capture_fixture):
    _, frames, index, records, detector = capture_fixture

    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        raise RuntimeError('original inference failure')

    module = fake_module(original)
    with pytest.raises(RuntimeError, match='original inference failure'):
        with flow.DetectCapture(module, index, records):
            module.detect(detector, frames[0])
    assert module.detect is original


def test_body_exception_restores_module(capture_fixture):
    _, _, index, records, _ = capture_fixture
    def original(*args, **kwargs): return []
    module = fake_module(original)
    with pytest.raises(RuntimeError, match='audit body failure'):
        with flow.DetectCapture(module, index, records):
            raise RuntimeError('audit body failure')
    assert module.detect is original


def test_model_mutation_during_capture_rejects_and_restores(capture_fixture):
    checkpoint, frames, index, records, detector = capture_fixture
    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        return []
    module = fake_module(original)
    with pytest.raises(ValueError):
        with flow.DetectCapture(module, index, records):
            module.detect(detector, frames[0])
            checkpoint.write_bytes(b'changed after measurement')
    assert module.detect is original


def test_constructor_rejects_two_pixel_hashes_mapping_same_source_frame(capture_fixture):
    _, frames, _, records, _ = capture_fixture
    module = fake_module(lambda *args, **kwargs: [])
    with pytest.raises(ValueError):
        flow.DetectCapture(module, {frame_digest(frames[0]): 4, frame_digest(frames[1]): 4}, records)



def test_primary_source_frames_cannot_move_backward(capture_fixture):
    _, frames, index, records, detector = capture_fixture
    seen = []
    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        seen.append(frame_digest(frame))
        return []
    module = fake_module(original)
    with pytest.raises(ValueError):
        with flow.DetectCapture(module, index, records):
            module.detect(detector, frames[2])
            module.detect(detector, frames[1])
    assert seen == [frame_digest(frames[2])]
    assert module.detect is original


def test_channel_audit_copies_only_appended_items_and_survives_later_mutation(capture_fixture):
    _, frames, index, records, detector = capture_fixture
    raw = [dict(prefix='do not capture')]
    closeups = [dict(prefix='do not capture')]
    off_pitch = [dict(prefix='do not capture')]
    returned = [dict(bbox=[1., 2., 3., 4.], confidence=.7)]
    crop = [1, 1, 8, 7]
    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        raw_candidates.append(dict(bbox=[1., 2., 3., 4.], confidence=.7, imgsz=imgsz))
        closeups.append(dict(bbox=[2., 3., 4., 5.], confidence=.4))
        off_pitch.append(dict(bbox=[3., 4., 5., 6.], confidence=.3))
        return returned
    module = fake_module(original)
    with flow.DetectCapture(module, index, records) as capture:
        result = module.detect(detector, frames[0], crop, raw_candidates=raw,
                               closeups=closeups, off_pitch=off_pitch)
        assert result is returned
    event = deepcopy(capture.calls[0])
    assert event['raw_candidates'] == raw[1:]
    assert event['closeup_candidates'] == closeups[1:]
    assert event['off_pitch_candidates'] == off_pitch[1:]
    assert event['regular_candidates'] == returned
    assert event['crop'] == crop
    assert event['model']['role'] == 'primary'
    assert event['model']['sha256'] == next(iter(records.values()))['sha256']
    assert event['frame_bgr_sha256'] == frame_digest(frames[0])
    assert event['inference_device_observer'] == event['predictor_backend_device'] == 'cuda:0'
    returned[0]['bbox'][0] = 99.
    raw[1]['confidence'] = .1
    closeups[1]['bbox'][0] = 99.
    off_pitch.clear()
    crop[0] = 5
    assert capture.calls[0] == event


@pytest.mark.parametrize('bad_frame', [None, np.zeros((8, 8), dtype=np.uint8),
    np.zeros((8, 8, 4), dtype=np.uint8), np.zeros((8, 8, 3), dtype=np.float32)])
def test_non_bgr_or_non_uint8_input_rejects_before_original(capture_fixture, bad_frame):
    _, _, index, records, detector = capture_fixture
    seen = []
    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        seen.append(True)
        return []
    module = fake_module(original)
    with pytest.raises(ValueError):
        with flow.DetectCapture(module, index, records):
            module.detect(detector, bad_frame)
    assert seen == []
    assert module.detect is original


def test_nested_capture_rejection_leaves_outer_wrapper_intact(capture_fixture):
    _, frames, index, records, detector = capture_fixture
    def original(detector, frame, crop=None, imgsz=1280, ball_class=32,
                 closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
        return []
    module = fake_module(original)
    with flow.DetectCapture(module, index, records) as outer:
        wrapper = module.detect
        with pytest.raises(ValueError):
            with flow.DetectCapture(module, index, records):
                pass
        assert module.detect is wrapper
        module.detect(detector, frames[0])
        assert len(outer.calls) == 1
    assert module.detect is original


class StubCapture:
    def __init__(self, images, cv2_module):
        self.images, self.cv2 = images, cv2_module
        self.position, self.released = 0, False
    def isOpened(self): return True
    def get(self, key):
        if key == self.cv2.CAP_PROP_FPS: return 25.
        if key == self.cv2.CAP_PROP_POS_FRAMES: return float(self.position)
        return 0.
    def set(self, key, value):
        assert key == self.cv2.CAP_PROP_POS_FRAMES
        self.position = int(value)
        return True
    def read(self):
        if self.position >= len(self.images): return False, None
        image = self.images[self.position].copy()
        self.position += 1
        return True, image
    def release(self): self.released = True


def index_fixture(tmp_path, monkeypatch, *, duplicate=False):
    import cv2
    source = tmp_path / 'source.avi'
    source.write_bytes(b'pinned source; decoding is stubbed')
    frames = [np.full((8, 12, 3), n * 17, dtype=np.uint8) for n in range(7)]
    if duplicate: frames[5] = frames[4].copy()
    capture = StubCapture(frames, cv2)
    monkeypatch.setattr(cv2, 'VideoCapture', lambda path: capture)
    return source, frames, capture


def test_predecode_preserves_original_nonzero_frame_numbers_and_hashes(tmp_path, monkeypatch):
    source, frames, capture = index_fixture(tmp_path, monkeypatch)
    index = flow.build_frame_index(source, 4, 2,
        expected_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), expected_fps=25.)
    assert dict(index) == {frame_digest(frames[4]): 4, frame_digest(frames[5]): 5}
    assert index.metadata['source_start_frame'] == 4
    assert index.metadata['processed_frames'] == 2
    assert index.metadata['frame_shape_hwc'] == [8, 12, 3]
    assert index.records == [
        dict(source_frame=n, frame_bgr_sha256=frame_digest(frames[n]),
             opencv_position_before_read=float(n), opencv_position_after_read=float(n + 1))
        for n in (4, 5)]
    assert capture.released


def test_duplicate_decoded_pixels_reject_ambiguous_frame_binding(tmp_path, monkeypatch):
    source, _, capture = index_fixture(tmp_path, monkeypatch, duplicate=True)
    with pytest.raises(ValueError, match='duplicate'):
        flow.build_frame_index(source, 4, 2)
    assert capture.released


def test_predecode_fps_mismatch_rejects_and_releases_capture(tmp_path, monkeypatch):
    source, _, capture = index_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='FPS'):
        flow.build_frame_index(source, 4, 2, expected_fps=30.)
    assert capture.released


def test_predecode_source_hash_mismatch_rejects_before_decode(tmp_path, monkeypatch):
    source, _, capture = index_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='SHA256'):
        flow.build_frame_index(source, 4, 2, expected_source_sha256='0' * 64)
    assert capture.position == 0


def test_predecode_wrong_frame_position_rejects_and_releases(tmp_path, monkeypatch):
    source, _, capture = index_fixture(tmp_path, monkeypatch)
    original_get = capture.get
    def wrong_position(key):
        if key == capture.cv2.CAP_PROP_POS_FRAMES: return original_get(key) + 1
        return original_get(key)
    capture.get = wrong_position
    with pytest.raises(ValueError, match='exact original source frame'):
        flow.build_frame_index(source, 4, 2)
    assert capture.released


def test_source_mutation_during_predecode_rejects(tmp_path, monkeypatch):
    source, _, capture = index_fixture(tmp_path, monkeypatch)
    original_read = capture.read
    def mutate_read():
        result = original_read()
        source.write_bytes(b'changed during decode')
        return result
    capture.read = mutate_read
    with pytest.raises(ValueError, match='changed during predecode'):
        flow.build_frame_index(source, 4, 2)
    assert capture.released


def test_premature_source_end_rejects_instead_of_fabricating_frame_index(tmp_path, monkeypatch):
    source, _, capture = index_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='exact original source frame'):
        flow.build_frame_index(source, 6, 2)
    assert capture.released


def write_csv_bytes(path, body):
    path.write_bytes(body)
    return path


def test_csv_comparison_requires_all_original_bytes_and_fields(tmp_path):
    data = b'source_frame,state,x,y,origin\r\n4,observed,123.45678901234567,85.25,primary\r\n'
    before = write_csv_bytes(tmp_path / 'before.csv', data)
    after = write_csv_bytes(tmp_path / 'after.csv', data)
    result = flow.compare_csv(before, after)
    assert result['byte_identical'] and result['fields_identical']
    assert result['baseline_rows'] == result['actual_rows'] == 1
    assert result['changed_rows'] == []
    assert result['baseline']['sha256'] == result['actual']['sha256']


def test_csv_comparison_keeps_exact_coordinate_difference(tmp_path):
    before = write_csv_bytes(tmp_path / 'before.csv',
        b'source_frame,state,x,y\n4,observed,123.45678901234567,85.25\n')
    after = write_csv_bytes(tmp_path / 'after.csv',
        b'source_frame,state,x,y\n4,observed,123.45678901234566,85.25\n')
    result = flow.compare_csv(before, after)
    assert not result['byte_identical'] and result['fields_identical']
    assert len(result['changed_rows']) == 1
    assert result['changed_rows'][0]['source_frame'] == '4'
    assert result['changed_rows'][0]['before']['x'] == '123.45678901234567'
    assert result['changed_rows'][0]['after']['x'] == '123.45678901234566'


def test_equal_decoded_csv_rows_do_not_hide_newline_or_field_order_changes(tmp_path):
    before = write_csv_bytes(tmp_path / 'before.csv', b'source_frame,state,x\r\n4,unknown,\r\n')
    newline = write_csv_bytes(tmp_path / 'newline.csv', b'source_frame,state,x\n4,unknown,\n')
    reordered = write_csv_bytes(tmp_path / 'reordered.csv', b'x,state,source_frame\r\n,unknown,4\r\n')
    a, b = flow.compare_csv(before, newline), flow.compare_csv(before, reordered)
    assert not a['byte_identical'] and a['fields_identical'] and a['changed_rows'] == []
    assert not b['byte_identical'] and not b['fields_identical'] and b['changed_rows'] == []


def test_csv_comparison_preserves_missing_row_difference(tmp_path):
    before = write_csv_bytes(tmp_path / 'before.csv', b'source_frame,state\n4,unknown\n5,observed\n')
    after = write_csv_bytes(tmp_path / 'after.csv', b'source_frame,state\n4,unknown\n')
    result = flow.compare_csv(before, after)
    assert not result['byte_identical']
    assert (result['baseline_rows'], result['actual_rows']) == (2, 1)
    assert result['changed_rows'] == [dict(row_index=1, source_frame='5',
        before=dict(source_frame='5', state='observed'), after=None)]


def test_existing_output_rejected_before_protocol_or_runtime(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Must not load pins or initialize runtime for an existing output')
    monkeypatch.setattr(flow, 'digest', forbidden)
    monkeypatch.setattr(flow, '_prepare_runtime', forbidden)
    with pytest.raises(FileExistsError):
        flow.run(tmp_path)


def test_protocol_hash_mismatch_rejects_without_output_or_runtime(tmp_path, monkeypatch):
    protocol = tmp_path / 'protocol.json'
    protocol.write_text('{}', encoding='utf-8')
    output = tmp_path / 'fresh'
    monkeypatch.setattr(flow, 'PROTOCOL', protocol)
    monkeypatch.setattr(flow, 'PROTOCOL_SHA256', '0' * 64)
    monkeypatch.setattr(flow, '_prepare_runtime', lambda: pytest.fail('Runtime initialized before pins'))
    with pytest.raises(ValueError, match='protocol SHA256'):
        flow.run(output)
    assert not output.exists()


def test_bound_record_mutation_rejects_even_if_path_is_unchanged(tmp_path):
    path = tmp_path / 'source.mp4'
    path.write_bytes(b'original bytes')
    records = {'source': flow.file_record(path)}
    flow._check_records(records)
    path.write_bytes(b'changed bytes')
    with pytest.raises(ValueError, match='SHA256.*source'):
        flow._check_records(records)


def test_frozen_code_mismatch_rejects_before_runtime_or_models(tmp_path, monkeypatch):
    protocol = tmp_path / 'protocol.json'
    protocol.write_text(__import__('json').dumps(dict(fixed_run=dict(source_start_frame=0,
        processed_frames=300, source_fps=25, search='association_verified', imgsz=960,
        fusion_policy='demand', quality_mode='edge'), inputs={})), encoding='utf-8')
    protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
    correction = tmp_path / 'scope.json'
    correction.write_text(__import__('json').dumps(dict(original_protocol_sha256=protocol_hash)), encoding='utf-8')
    phase = tmp_path / 'phase026'
    freeze = phase / 'candidate_v2/final_freeze.json'
    freeze.parent.mkdir(parents=True)
    freeze.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(flow, 'PROTOCOL', protocol)
    monkeypatch.setattr(flow, 'PROTOCOL_SHA256', protocol_hash)
    monkeypatch.setattr(flow, 'SCOPE_CORRECTION', correction)
    monkeypatch.setattr(flow, 'SCOPE_CORRECTION_SHA256', hashlib.sha256(correction.read_bytes()).hexdigest())
    monkeypatch.setattr(flow, 'PHASE026', phase)
    monkeypatch.setattr(flow, 'FREEZE_SHA256', '0' * 64)
    monkeypatch.setattr(flow, '_prepare_runtime', lambda: pytest.fail('Runtime initialized before code pins'))
    output = tmp_path / 'fresh'
    with pytest.raises(ValueError, match='Frozen026'):
        flow.run(output)
    assert not output.exists()


def test_real_detect_filters_unchanged_and_predicts_exactly_once_per_observed_call(capture_fixture):
    from vision import track_ball
    checkpoint, _, _, records, _ = capture_fixture
    image = np.full((100, 100, 3), (0, 160, 0), dtype=np.uint8)
    image[20:31, 20:31] = 255
    class Values:
        def __init__(self, value): self.value = value
        def cpu(self): return self
        def tolist(self): return deepcopy(self.value)
    class Detector:
        ckpt_path = str(checkpoint)
        predictor = SimpleNamespace(model=SimpleNamespace(device='cpu'))
        def __init__(self): self.calls = []
        def predict(self, frame, **kwargs):
            self.calls.append((frame, deepcopy(kwargs)))
            boxes = SimpleNamespace(xyxy=Values([[20., 20., 30., 30.],
                [0., 40., 10., 50.], [10., 10., 80., 80.]]), conf=Values([.6, .7, .8]))
            return [SimpleNamespace(boxes=boxes)]
    detector = Detector()
    module = fake_module(track_ball.detect)
    before = module.detect(detector, image, imgsz=960, ball_class=0, edge_guard=True)
    with flow.DetectCapture(module, {frame_digest(image): 9}, records) as capture:
        after = module.detect(detector, image, imgsz=960, ball_class=0, edge_guard=True)
    assert before == after == [dict(bbox=[20., 20., 30., 30.], confidence=.6)]
    assert len(detector.calls) == 2
    assert detector.calls[0][0] is detector.calls[1][0] is image
    assert detector.calls[0][1] == detector.calls[1][1] == dict(classes=[0], conf=.05, imgsz=960, verbose=False)
    assert len(capture.calls[0]['raw_candidates']) == 3
    assert capture.calls[0]['regular_candidates'] == before
    assert module.detect is track_ball.detect
