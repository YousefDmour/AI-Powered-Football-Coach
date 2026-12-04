"""Final control ink must follow causal data, original frames and immutable inputs."""
import copy
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision import control_overlay
from vision.control_overlay import GREEN, draw_control_frame, render_control_video
from vision.video_dashboard import load_timeline


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(tmp_path, *, source_count=10, source_fps=12.5, duplicate=False):
    source = tmp_path / 'original.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), source_fps, (640, 360))
    assert writer.isOpened(), 'A local MJPEG writer is needed for the media integration test'
    try:
        for number in range(source_count):
            writer.write(np.full((360, 640, 3), 30 + number * 20, dtype=np.uint8))
    finally:
        writer.release()
    player_dir, ball_dir = tmp_path / 'players', tmp_path / 'ball'
    player_dir.mkdir(); ball_dir.mkdir()
    players, balls = player_dir / 'tracks.csv', ball_dir / 'ball_tracks.csv'
    with players.open('w', encoding='utf-8', newline='') as stream:
        fields = ['source_frame', 'time_seconds', 'track_id', 'team', 'x1', 'y1', 'x2', 'y2']
        rows = csv.DictWriter(stream, fieldnames=fields)
        rows.writeheader()
        for number in range(3, 9):
            row = dict(source_frame=number, time_seconds=number / 12.5, track_id='current',
                       team='team_a', x1=300, y1=150, x2=340, y2=250)
            rows.writerow(row)
            if duplicate and number == 5:
                rows.writerow(row)
    with balls.open('w', encoding='utf-8', newline='') as stream:
        rows = csv.DictWriter(stream, fieldnames=['source_frame', 'time_seconds', 'state', 'x', 'y'])
        rows.writeheader()
        for number in range(3, 9):
            rows.writerow(dict(source_frame=number, time_seconds=number / 12.5,
                               state='unknown' if number == 6 else 'observed',
                               x='' if number == 6 else 320, y='' if number == 6 else 250))
    metadata = dict(source=str(source.resolve()), source_sha256=digest(source), source_fps=12.5,
                    source_start_frame=3, processed_frames=6, scene_cuts=[8])
    players.with_name('summary.json').write_text(json.dumps(dict(metadata, stride=1)), encoding='utf-8')
    balls.with_name('summary.json').write_text(
        json.dumps(dict(metadata, cached_players_csv=str(players.resolve()))), encoding='utf-8')
    balls.with_name('control_context.json').write_text(json.dumps(dict(
        source_sha256=metadata['source_sha256'], source_start_frame=3, processed_frames=6,
        players_sha256=digest(players), ball_sha256=digest(balls),
        records=[dict(source_frame=7, conflicts={'current': {}})])), encoding='utf-8')
    return source, players, balls, load_timeline(players, balls)


def decode(path):
    cap = cv2.VideoCapture(str(path))
    images = []
    try:
        assert cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, image = cap.read()
            if not ok:
                break
            images.append(image)
    finally:
        cap.release()
    return fps, images


def geometry(players):
    with players.open(encoding='utf-8', newline='') as stream:
        return {int(row['source_frame']): [row] for row in csv.DictReader(stream)}


def test_original_window_final_owner_and_media_provenance_roundtrip(tmp_path, monkeypatch):
    source, players, balls, timeline = replay(tmp_path)
    before = {path: path.read_bytes() for path in (source, players, balls)}
    text_calls = []
    original_put_text = cv2.putText

    def observe_text(image, text, *args, **kwargs):
        text_calls.append(text)
        return original_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(control_overlay.cv2, 'putText', observe_text)
    output = tmp_path / 'published' / 'final.mp4'
    report = render_control_video(players, balls, timeline, output)
    fps, images = decode(output)
    _, original = decode(source)
    assert fps == pytest.approx(12.5, abs=.001)
    assert len(images) == 6
    assert [frame['possession']['reason'] for frame in timeline['frames']] == [
        'confirming', 'confirming', 'controlled', 'ball_missing', 'context_contested', 'confirming']
    assert [text for text in text_calls if text.startswith('CONTROL ')] == ['CONTROL current']
    # This region is outside all annotations. Its value also detects an accidental
    # frame-zero start or use of a previously annotated source instead of raw media.
    for offset, image in enumerate(images, 3):
        assert np.abs(image[310:350, 570:620].astype(int)
                      - original[offset][310:350, 570:620].astype(int)).max() <= 5
    assert images[2][200, 300, 1] > 170
    assert images[2][200, 300, 1] > images[2][200, 300, 2] + 100
    assert report['source_start_frame'] == 3 and report['processed_frames'] == 6
    assert report['source_sha256'] == digest(source)
    assert report['output_sha256'] == digest(output)
    assert report['input_sha256'][str(players.resolve())] == digest(players)
    assert report['input_sha256'][str(balls.with_name('control_context.json').resolve())]
    assert report['timeline_sha256'] == hashlib.sha256(
        json.dumps(timeline, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert all(path.read_bytes() == data for path, data in before.items())
    assert list(output.parent.iterdir()) == [output]


def test_drawing_copies_raw_image_and_never_highlights_unresolved_frames(tmp_path):
    _, players, _, timeline = replay(tmp_path)
    people = geometry(players)
    image = np.arange(360 * 640 * 3, dtype=np.uint32).reshape(360, 640, 3).astype(np.uint8)
    before = image.copy()
    for frame in timeline['frames']:
        result = draw_control_frame(image, frame, people[frame['source_frame']],
                                    cut=frame['source_frame'] == 8)
        assert np.array_equal(image, before)
        assert np.array_equal(result[300:, 500:], image[300:, 500:])
        green = np.all(result[150:251, 295:346] == GREEN, axis=2)
        assert bool(green.any()) == (frame['source_frame'] == 5)


@pytest.mark.parametrize('failure', ['missing_ball', 'cut', 'missing_owner', 'wrong_team', 'duplicate_owner'])
def test_assigned_ink_requires_exact_current_measured_owner(tmp_path, failure):
    _, players, _, timeline = replay(tmp_path)
    frame = copy.deepcopy(timeline['frames'][2])
    people = geometry(players)[5]
    if failure == 'missing_ball':
        frame['ball'] = None
    elif failure == 'missing_owner':
        people = []
    elif failure == 'wrong_team':
        people[0]['team'] = 'team_b'
    elif failure == 'duplicate_owner':
        people = people * 2
    with pytest.raises(ValueError, match='current measured|current player'):
        draw_control_frame(np.zeros((360, 640, 3), np.uint8), frame, people, cut=failure == 'cut')


def test_existing_destination_is_preserved_without_inspecting_inputs(tmp_path):
    output = tmp_path / 'keep.mp4'
    output.write_bytes(b'existing review')
    with pytest.raises(FileExistsError):
        render_control_video(tmp_path / 'missing_players.csv', tmp_path / 'missing_ball.csv', {}, output)
    assert output.read_bytes() == b'existing review'


@pytest.mark.parametrize('failure', ['source_hash', 'timeline', 'duplicate'])
def test_invalid_provenance_or_owner_inventory_fails_before_publication(tmp_path, failure):
    source, players, balls, timeline = replay(tmp_path, duplicate=failure == 'duplicate')
    if failure == 'source_hash':
        source.write_bytes(b'replaced source at same path')
    elif failure == 'timeline':
        timeline['frames'][2]['possession']['track_id'] = 'a different player'
    output = tmp_path / 'uncreated' / 'result.mp4'
    with pytest.raises(ValueError, match='hash mismatch|current causal inputs|Duplicate anonymous'):
        render_control_video(players, balls, timeline, output)
    assert not output.parent.exists()


@pytest.mark.parametrize('failure', ['source_fps', 'short_source'])
def test_media_mismatch_never_publishes_partial_video(tmp_path, failure):
    _, players, balls, timeline = replay(tmp_path, source_fps=25 if failure == 'source_fps' else 12.5,
                                        source_count=5 if failure == 'short_source' else 10)
    output = tmp_path / 'rendered' / 'result.mp4'
    with pytest.raises(ValueError, match='FPS differs|ends or changes dimensions'):
        render_control_video(players, balls, timeline, output)
    assert not output.exists()
    assert not output.parent.exists() or not list(output.parent.iterdir())


def test_inputs_changed_during_render_fail_without_publishing(tmp_path, monkeypatch):
    _, players, balls, timeline = replay(tmp_path)
    original_draw = control_overlay.draw_control_frame
    changed = False

    def change_input(image, frame, people, **kwargs):
        nonlocal changed
        if not changed:
            balls.write_bytes(balls.read_bytes() + b'\n')
            changed = True
        return original_draw(image, frame, people, **kwargs)

    monkeypatch.setattr(control_overlay, 'draw_control_frame', change_input)
    output = tmp_path / 'rendered' / 'result.mp4'
    with pytest.raises(ValueError, match='inputs changed'):
        render_control_video(players, balls, timeline, output)
    assert not output.exists()
    assert not list(output.parent.iterdir())


def test_encoded_output_is_checked_for_fps_and_exact_frame_count(tmp_path):
    source, _, _, _ = replay(tmp_path)
    with pytest.raises(ValueError, match='FPS or dimensions'):
        control_overlay._check_video(source, 25, (640, 360), 10)
    with pytest.raises(ValueError, match='frame count'):
        control_overlay._check_video(source, 12.5, (640, 360), 9)


def test_destination_created_during_render_is_preserved(tmp_path, monkeypatch):
    _, players, balls, timeline = replay(tmp_path)
    output = tmp_path / 'rendered' / 'result.mp4'
    original_check = control_overlay._check_video

    def competing_publish(*args, **kwargs):
        original_check(*args, **kwargs)
        output.write_bytes(b'another completed review')

    monkeypatch.setattr(control_overlay, '_check_video', competing_publish)
    with pytest.raises(FileExistsError):
        render_control_video(players, balls, timeline, output)
    assert output.read_bytes() == b'another completed review'
    assert list(output.parent.iterdir()) == [output]


def test_prepare_delivers_final_control_vp8_with_source_window_and_bound_metadata(tmp_path):
    from vision.video_dashboard import prepare

    source, players, balls, expected = replay(tmp_path)
    inputs = (source, players, balls, players.with_name('summary.json'),
              balls.with_name('summary.json'), balls.with_name('control_context.json'))
    before = {path: path.read_bytes() for path in inputs}
    # The production bundle must be rendered from raw media. No older ball/person
    # overlay is supplied, so an accidental return to that path cannot pass.
    assert not balls.with_name('ball_and_teams.mp4').exists()
    output = tmp_path / 'bundles' / 'final'
    prepare(players, balls, output)
    delivered = json.loads((output / 'data.json').read_text(encoding='utf-8'))
    overlay = json.loads((output / 'overlay.json').read_text(encoding='utf-8'))
    video = output / 'clip.webm'
    fps, images = decode(video)
    _, original = decode(source)
    assert fps == pytest.approx(expected['fps'], abs=.001)
    assert len(images) == len(expected['frames']) == 6
    assert all(image.shape == (360, 640, 3) for image in images)
    for index, image in enumerate(images):
        # Two actual encoding stages retain this unannotated corner closely.
        # Different gray values uniquely identify all original source offsets.
        brightness = float(image[310:350, 570:620].mean())
        distances = [abs(brightness - float(raw[310:350, 570:620].mean())) for raw in original]
        assert int(np.argmin(distances)) == index + 3
        assert distances[index + 3] < 10
        edge = image[190:210, 298:303].astype(int)
        green = (edge[:, :, 1] > 140) & (edge[:, :, 1] - edge[:, :, 0] > 70) \
            & (edge[:, :, 1] - edge[:, :, 2] > 70)
        assigned = expected['frames'][index]['possession']['team'] == 'team_a'
        assert bool(green.any()) == assigned
    assert overlay['method'] == 'final_causal_visible_control_overlay'
    assert overlay['source_start_frame'] == 3 and overlay['processed_frames'] == 6
    assert overlay['fps'] == pytest.approx(12.5)
    assert overlay['source_sha256'] == digest(source)
    assert overlay['video'] == 'clip.webm' and overlay['video_sha256'] == digest(video)
    assert len(overlay['intermediate_mp4_sha256']) == 64
    assert 'output' not in overlay and 'output_sha256' not in overlay
    assert overlay['input_sha256'] == {str(path.resolve()): digest(path) for path in inputs}
    assert overlay['renderer_sha256'] == digest(Path(control_overlay.__file__))
    expected_timeline_hash = hashlib.sha256(json.dumps(
        expected, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert overlay['timeline_sha256'] == expected_timeline_hash
    metadata = delivered.pop('video_overlay')
    assert metadata == {key: overlay[key] for key in (
        'method', 'source_sha256', 'source_start_frame', 'processed_frames',
        'renderer_sha256', 'timeline_sha256', 'video_sha256')}
    assert delivered == expected  # Rendering cannot rewrite any causal decision.
    assert all(path.read_bytes() == contents for path, contents in before.items())
    assert {path.name for path in output.iterdir()} == {'clip.webm', 'data.json', 'overlay.json'}
    assert list(output.parent.iterdir()) == [output]


def test_prepare_does_not_publish_or_leave_staging_after_webm_failure(tmp_path, monkeypatch):
    from vision import video_dashboard

    _, players, balls, _ = replay(tmp_path)
    output = tmp_path / 'bundles' / 'failed'
    original_encode = video_dashboard._encode_webm
    encoded = []

    def fail_after_encoding(source, destination, timeline):
        assert source.name == 'final_control.mp4'
        original_encode(source, destination, timeline)
        encoded.append(digest(destination))
        raise OSError('Simulated failure after VP8 encoding')

    monkeypatch.setattr(video_dashboard, '_encode_webm', fail_after_encoding)
    with pytest.raises(OSError, match='after VP8 encoding'):
        video_dashboard.prepare(players, balls, output)
    assert len(encoded) == 1  # The failure happened after real intermediate work.
    assert not output.exists()
    assert not list(output.parent.iterdir())
