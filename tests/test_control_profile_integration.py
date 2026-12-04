"""Real synthetic media checks for the optional, hash-bound continuity profile."""
from copy import deepcopy
import csv
import hashlib
import inspect
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

from vision import control_overlay, process_replay, video_dashboard
from vision.continuity_control import ConfirmedOwnerPossession
from vision.control_profiles import control_profile_metadata, profile_inventory
from vision.possession import Possession
from vision.temporal_control import TemporalPossession


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def moving_replay(tmp_path):
    """Offset source with a real standard anchor, wider motion, missing ball and cut."""
    start, count, fps = 4, 12, 25.
    source = tmp_path / 'original.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), fps, (800, 600))
    assert writer.isOpened(), 'The integration test needs a local MJPEG encoder'
    try:
        for number in range(start+count+2):
            writer.write(np.full((600, 800, 3), 5+14*number, np.uint8))
    finally:
        writer.release()
    player_dir, ball_dir = tmp_path / 'players', tmp_path / 'ball'
    player_dir.mkdir(); ball_dir.mkdir()
    players, balls = player_dir / 'tracks.csv', ball_dir / 'ball_tracks.csv'
    geometry = {}
    measured = []
    with players.open('w', encoding='utf-8', newline='') as stream:
        rows = csv.DictWriter(stream, fieldnames=[
            'source_frame', 'time_seconds', 'track_id', 'team', 'x1', 'y1', 'x2', 'y2'])
        rows.writeheader()
        for index in range(count):
            number = start+index
            feet = [('owner', (200.+8*index, 300.)), ('bg1', (50., 120.)),
                    ('bg2', (750., 120.)), ('bg3', (750., 550.)), ('bg4', (50., 550.))]
            geometry[number] = []
            for track, (x, y) in feet:
                row = dict(source_frame=number, time_seconds=number/fps, track_id=track,
                           team='team_a', x1=x-10, y1=y-100, x2=x+10, y2=y)
                geometry[number].append(row)
                rows.writerow(row)
    with balls.open('w', encoding='utf-8', newline='') as stream:
        rows = csv.DictWriter(stream, fieldnames=['source_frame', 'time_seconds', 'state', 'x', 'y'])
        rows.writeheader()
        for index in range(count):
            number = start+index
            point = None if index == 6 else {'x': 200.+8*index+(0 if index < 3 else 50.), 'y': 300.}
            measured.append(point)
            rows.writerow(dict(source_frame=number, time_seconds=number/fps,
                               state='unknown' if point is None else 'observed',
                               x='' if point is None else point['x'], y='' if point is None else point['y']))
    shared = dict(source=str(source.resolve()), source_sha256=digest(source), source_fps=fps,
                  source_start_frame=start, processed_frames=count, scene_cuts=[start+8])
    person_model, ball_model = tmp_path / 'person.pt', tmp_path / 'ball.pt'
    person_model.write_bytes(b'synthetic person provenance; no inference')
    ball_model.write_bytes(b'synthetic ball provenance; no inference')
    players.with_name('summary.json').write_text(json.dumps(dict(
        shared, stride=1, model=str(person_model.resolve()), model_sha256=digest(person_model))), encoding='utf-8')
    balls.with_name('summary.json').write_text(json.dumps(dict(
        shared, cached_players_csv=str(players.resolve()), model=str(ball_model.resolve()),
        model_sha256=digest(ball_model))), encoding='utf-8')
    return dict(source=source, players=players, balls=balls, geometry=geometry, measured=measured,
                start=start, count=count, fps=fps)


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


def _spec(data):
    return dict(id='synthetic', source_sha256=digest(data['source']), source_fps=data['fps'],
                start_frame=data['start'], count=data['count'], width=800, height=600)


def test_default_and_explicit_standard_keep_frozen_baseline_frames(tmp_path):
    data = moving_replay(tmp_path)
    default = video_dashboard.load_timeline(data['players'], data['balls'])
    explicit = video_dashboard.load_timeline(data['players'], data['balls'], control_profile='standard')
    assert default == explicit
    assert [frame['possession']['team'] for frame in default['frames']] == [
        'unknown', 'unknown', 'team_a', 'unknown', 'unknown', 'unknown',
        'unknown', 'unknown', 'unknown', 'unknown', 'unknown', 'unknown']
    # Frozen original standard frame payload, including counts/coverage/reasons.
    assert canonical_digest(default['frames']) == '442e4b5a9d47e077f7d058926647cfbad7d2d0cbae5d7888d69911a4e1ad2504'


def test_temporal_prepare_renders_real_extension_original_offset_and_unchanged_measurements(tmp_path):
    data = moving_replay(tmp_path)
    inputs = [data[key] for key in ('source', 'players', 'balls')]
    inputs += [data['players'].with_name('summary.json'), data['balls'].with_name('summary.json')]
    before = {path: path.read_bytes() for path in inputs}
    baseline = video_dashboard.load_timeline(data['players'], data['balls'])
    selected = video_dashboard.load_timeline(data['players'], data['balls'], control_profile='temporal')
    expected_teams = ['unknown', 'unknown', 'team_a', 'unknown', 'unknown', 'team_a',
                      'unknown', 'team_a', 'unknown', 'unknown', 'unknown', 'unknown']
    assert [frame['possession']['team'] for frame in selected['frames']] == expected_teams
    assert baseline['frames'][5]['possession']['team'] == 'unknown'
    assert selected['frames'][5]['possession']['control_source'] == 'continuity'
    assert [frame['ball'] for frame in selected['frames']] == data['measured']
    metadata = selected['control_profile']
    assert metadata == control_profile_metadata(data['fps'], 'temporal')
    assert metadata['parameters'] == ConfirmedOwnerPossession.profile()
    assert metadata['parameters_sha256'] == canonical_digest(metadata['parameters'])
    assert metadata['policy_code_sha256'] == digest(Path(inspect.getsourcefile(ConfirmedOwnerPossession)))
    assert metadata['baseline_code_sha256'] == digest(Path(inspect.getsourcefile(Possession)))
    assert metadata['parameters']['dependency_module_sha256'] == {
        'vision/possession.py': digest(Path(inspect.getsourcefile(Possession))),
        'vision/temporal_control.py': digest(Path(inspect.getsourcefile(TemporalPossession)))}
    output = tmp_path / 'bundles' / 'temporal'
    video_dashboard.prepare(data['players'], data['balls'], output, control_profile='temporal')
    delivered = json.loads((output / 'data.json').read_text(encoding='utf-8'))
    overlay = json.loads((output / 'overlay.json').read_text(encoding='utf-8'))
    fps, images = decode(output / 'clip.webm')
    _, originals = decode(data['source'])
    assert fps == pytest.approx(data['fps'], abs=.001) and len(images) == data['count']
    for index, image in enumerate(images):
        # Source brightness uniquely identifies the nonzero original-frame offset.
        corner = image[570:590, 650:700]
        distances = [abs(float(corner.mean())-float(raw[570:590, 650:700].mean())) for raw in originals]
        assert int(np.argmin(distances)) == data['start']+index
        assert distances[data['start']+index] < 10
        left = round(data['geometry'][data['start']+index][0]['x1'])
        edge = image[220:250, left-2:left+3].astype(int)
        green = ((edge[:, :, 1] > 140) & (edge[:, :, 1]-edge[:, :, 0] > 70)
                 & (edge[:, :, 1]-edge[:, :, 2] > 70))
        assert bool(green.any()) == (expected_teams[index] == 'team_a')
    assert delivered.pop('video_overlay')['video_sha256'] == digest(output / 'clip.webm')
    assert delivered == selected
    assert overlay['timeline_sha256'] == canonical_digest(selected)
    assert overlay['source_start_frame'] == data['start'] and overlay['processed_frames'] == data['count']
    inventory = profile_inventory(selected)
    for entry in inventory:
        assert overlay['input_sha256'][entry['path']] == entry['sha256']
    assert all(path.read_bytes() == payload for path, payload in before.items())
    assert {path.name for path in output.iterdir()} == {'clip.webm', 'data.json', 'overlay.json'}
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize('tamper', ['parameters', 'rehash_parameters', 'policy_code', 'baseline_code', 'dependency'])
def test_profile_tampering_fails_before_any_media_publication(tmp_path, tamper):
    data = moving_replay(tmp_path)
    timeline = video_dashboard.load_timeline(data['players'], data['balls'], control_profile='temporal')
    metadata = timeline['control_profile']
    if tamper in ('parameters', 'rehash_parameters'):
        metadata['parameters']['maximum_anchor_age_seconds'] = 99.
        if tamper == 'rehash_parameters':
            metadata['parameters_sha256'] = canonical_digest(metadata['parameters'])
    elif tamper == 'policy_code':
        metadata['policy_code_sha256'] = '0'*64
    elif tamper == 'baseline_code':
        metadata['baseline_code_sha256'] = '0'*64
    elif tamper == 'dependency':
        metadata['parameters']['dependency_module_sha256']['vision/temporal_control.py'] = '0'*64
        metadata['parameters_sha256'] = canonical_digest(metadata['parameters'])
    output = tmp_path / 'unpublished' / 'final.mp4'
    with pytest.raises(ValueError, match='[Pp]arameter|code hashes|[Pp]rofile'):
        control_overlay.render_control_video(data['players'], data['balls'], timeline, output)
    assert not output.parent.exists()


def test_prepare_removes_staging_when_selected_profile_metadata_is_tampered(tmp_path, monkeypatch):
    data = moving_replay(tmp_path)
    timeline = video_dashboard.load_timeline(data['players'], data['balls'], control_profile='temporal')
    timeline['control_profile']['policy_code_sha256'] = '0'*64
    monkeypatch.setattr(video_dashboard, 'load_timeline', lambda *args, **kwargs: deepcopy(timeline))
    output = tmp_path / 'bundles' / 'not_published'
    with pytest.raises(ValueError, match='code hashes|[Pp]rofile'):
        video_dashboard.prepare(data['players'], data['balls'], output, control_profile='temporal')
    assert not output.exists()
    assert not output.parent.exists() or not list(output.parent.iterdir())


def test_review_runtime_verifies_selected_profile_and_inventories_all_controller_dependencies(tmp_path):
    from vision.evaluate_control_review import _runtime

    data = moving_replay(tmp_path)
    timeline = video_dashboard.load_timeline(data['players'], data['balls'], control_profile='temporal')
    saved = tmp_path / 'timeline.json'
    saved.write_text(json.dumps(timeline), encoding='utf-8')
    paths = dict(players_csv=data['players'], ball_csv=data['balls'], timeline=saved)
    runtime = _runtime(_spec(data), paths, rebuild=True, media=True)
    dependencies = {Path(inspect.getsourcefile(cls)).resolve()
                    for cls in (ConfirmedOwnerPossession, Possession, TemporalPossession)}
    controller_records = [record for record in runtime['models']
                          if record['role'].startswith(('control_', 'baseline_control_'))]
    assert dependencies == {Path(record['path']).resolve() for record in controller_records}
    assert all(record['sha256'] == digest(record['path']) for record in controller_records)
    assert runtime['frames'][data['start']+5]['possession']['control_source'] == 'continuity'
    timeline['control_profile']['policy_code_sha256'] = '0'*64
    saved.write_text(json.dumps(timeline), encoding='utf-8')
    with pytest.raises(ValueError, match='code hashes|[Pp]rofile'):
        _runtime(_spec(data), paths, rebuild=False)


@pytest.mark.parametrize('selected_profile', [None, 'standard', 'temporal'])
def test_cli_forwards_selected_profile_and_preserves_default_positional_call(tmp_path, monkeypatch, selected_profile):
    from vision import team_tracking, track_ball

    source, model = tmp_path / 'video.mp4', tmp_path / 'ball.pt'
    source.write_bytes(b'synthetic source; inference stubbed')
    model.write_bytes(b'synthetic model; inference stubbed')
    output = tmp_path / 'replay'
    calls = []

    def people(**kwargs):
        calls.append(('people', kwargs))
        kwargs['output'].mkdir(parents=True)
        (kwargs['output'] / 'summary.json').write_text(json.dumps(dict(processed_frames=3)))

    monkeypatch.setattr(team_tracking, 'run', people)
    monkeypatch.setattr(track_ball, 'run', lambda **kwargs: calls.append(('ball', kwargs)))
    monkeypatch.setattr(video_dashboard, 'prepare', lambda *args, **kwargs: calls.append(('prepare', (args, kwargs))))
    arguments = ['process_replay', str(source), str(output), '--frames', '3',
                 '--ball-model', str(model), '--no-control-context']
    if selected_profile is not None:
        arguments += ['--control-profile', selected_profile]
    monkeypatch.setattr(sys, 'argv', arguments)
    process_replay.main()
    assert [name for name, _ in calls] == ['people', 'ball', 'prepare']
    args, kwargs = calls[-1][1]
    assert args == (output / 'players' / 'tracks.csv', output / 'ball' / 'ball_tracks.csv', output / 'bundle')
    assert kwargs == ({'control_profile': 'temporal'} if selected_profile == 'temporal' else {})


def test_invalid_cli_control_profile_stops_before_output_or_neural_inference(tmp_path, monkeypatch):
    from vision import team_tracking, track_ball

    monkeypatch.setattr(team_tracking, 'run', lambda **kwargs: pytest.fail('Unexpected person inference'))
    monkeypatch.setattr(track_ball, 'run', lambda **kwargs: pytest.fail('Unexpected ball inference'))
    output = tmp_path / 'uncreated'
    monkeypatch.setattr(sys, 'argv', ['process_replay', 'missing_video.mp4', str(output),
                                   '--control-profile', 'invented'])
    with pytest.raises(SystemExit) as error:
        process_replay.main()
    assert error.value.code == 2 and not output.exists()


def test_unavailable_temporal_policy_stops_before_neural_output(tmp_path, monkeypatch):
    from vision import control_profiles, team_tracking, track_ball

    source, model = tmp_path / 'video.mp4', tmp_path / 'ball.pt'
    source.write_bytes(b'synthetic source; inference must not start')
    model.write_bytes(b'synthetic model; inference must not start')
    output = tmp_path / 'uncreated'
    calls = []

    def unavailable(fps, name):
        calls.append((fps, name))
        raise ValueError('Synthetic controller dependency unavailable')

    monkeypatch.setattr(control_profiles, 'control_profile_metadata', unavailable)
    monkeypatch.setattr(team_tracking, 'run', lambda **kwargs: pytest.fail('Unexpected person inference'))
    monkeypatch.setattr(track_ball, 'run', lambda **kwargs: pytest.fail('Unexpected ball inference'))
    monkeypatch.setattr(sys, 'argv', ['process_replay', str(source), str(output), '--ball-model', str(model),
                                   '--control-profile', 'temporal'])
    with pytest.raises(SystemExit) as error:
        process_replay.main()
    assert error.value.code == 2 and not output.exists()
    assert calls == [(25., 'temporal')]
