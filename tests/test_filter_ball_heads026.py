"""Synthetic media integration checks for the optional current-pose cache filter.

These tests verify publication, current-frame bindings and withholding behavior;
they do not measure ball, heading, contact or pose accuracy.
"""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision import filter_ball_heads
from vision.control_context import load_context
from vision.head_pose_guard import HeadPoseGuard, POSE_MODEL_SHA256


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


def read_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def original_columns(rows):
    return [{key: value for key, value in row.items()
             if key not in ('head_filter_applied', 'head_filter_reason')} for row in rows]


def write_rows(path, rows, fields=None):
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(tmp_path, *, count=5, cut=None, missing_player=None, unknown_ball=None):
    """A nonzero source offset whose pixel content identifies the current frame."""
    start, fps = 4, 25.
    source = tmp_path / 'source.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), fps, (400, 400))
    assert writer.isOpened(), 'A local MJPEG encoder is required for these media checks'
    try:
        for number in range(start+count+2):
            image = np.full((400, 400, 3), 7+number*11, np.uint8)
            image[330:390, 300:390] = (10+number*5, 40+number*4, 70+number*3)
            writer.write(image)
    finally:
        writer.release()
    decoded = {}
    capture = cv2.VideoCapture(str(source))
    try:
        assert capture.isOpened()
        for number in range(start+count+2):
            ok, image = capture.read()
            assert ok
            decoded[number] = image
    finally:
        capture.release()

    people_dir, ball_dir = tmp_path / 'players', tmp_path / 'ball'
    people_dir.mkdir()
    ball_dir.mkdir()
    people, ball = people_dir / 'tracks.csv', ball_dir / 'ball_tracks.csv'
    player_rows, ball_rows = [], []
    for index in range(count):
        number = start+index
        if index != missing_player:
            player_rows.append(dict(source_frame=str(number), time_seconds=str(number/fps),
                                    track_id='0:4', team='team_a',
                                    x1='100.000', y1='100.000', x2='200.000', y2='300.000'))
        unknown = index == unknown_ball
        ball_rows.append(dict(source_frame=str(number), time_seconds=str(number/fps),
                              state='unknown' if unknown else 'observed',
                              x='' if unknown else '150.000', y='' if unknown else '110.000',
                              confidence='' if unknown else '.7100', candidate_count='9',
                              search='cached_selected_detector', raw_note='keep="quoted", raw'))
    write_rows(people, player_rows)
    write_rows(ball, ball_rows)
    person_model, ball_model = tmp_path / 'person.pt', tmp_path / 'ball.pt'
    person_model.write_bytes(b'Synthetic person model provenance; never inference')
    ball_model.write_bytes(b'Synthetic ball model provenance; never inference')
    shared = dict(source=str(source.resolve()), source_sha256=digest(source), source_fps=fps,
                  source_start_frame=start, processed_frames=count,
                  scene_cuts=[] if cut is None else [start+cut])
    write_json(people.with_name('summary.json'), dict(
        shared, stride=1, model=str(person_model.resolve()), model_sha256=digest(person_model)))
    write_json(ball.with_name('summary.json'), dict(
        shared, cached_players_csv=str(people.resolve()), model=str(ball_model.resolve()),
        model_sha256=digest(ball_model), wall_seconds=123.456, processing_fps=987.65,
        observed_frames=sum(row['state'] == 'observed' for row in ball_rows)))
    # Deliberately bind an old context to the unfiltered CSV. It must never be copied.
    old_context = dict(source_sha256=shared['source_sha256'], source_start_frame=start,
                       processed_frames=count, players_sha256=digest(people),
                       ball_sha256=digest(ball), records=[], old_raw_context=True)
    write_json(ball.with_name('control_context.json'), old_context)
    return dict(source=source, players=people, ball=ball, start=start, count=count, fps=fps,
                decoded=decoded, person_model=person_model, ball_model=ball_model,
                inputs=[source, people, ball, people.with_name('summary.json'),
                        ball.with_name('summary.json'), ball.with_name('control_context.json')])


def anatomical_record(request, *, wrist_protects=False):
    x, y = request['selected_ball']['x'], request['selected_ball']['y']
    points = [[x, y+100.] for _ in range(17)]
    for index, (dx, dy) in enumerate([(0, 0), (-5, -2), (5, -2), (-8, 2), (8, 2)]):
        points[index] = [x+dx, y+dy]
    for index, offset in {7:(-20, 80), 8:(20, 80), 9:(-35, 100), 10:(35, 100)}.items():
        points[index] = [x+offset[0], y+offset[1]]
    if wrist_protects:
        points[10] = [x, y]
    return dict(source_frame=request['source_frame'], track_id=request['track_id'],
                model_sha256=POSE_MODEL_SHA256,
                poses=[dict(bbox=list(request['person_bbox']), confidence=.9,
                            keypoints_xy=points, keypoints_conf=[.9]*17)])


def observer_for(data, *, wrist_protects=False, mutate=None):
    calls = []
    def observe(frame_bgr, request):
        number = request['source_frame']
        assert frame_bgr.dtype == np.uint8 and frame_bgr.shape == (400, 400, 3)
        assert np.array_equal(frame_bgr, data['decoded'][number]), 'Observer received a stale source frame'
        assert request['source'] == str(data['source'].resolve())
        assert request['source_sha256'] == digest(data['source'])
        assert request['fps'] == data['fps']
        assert request['track_id'] == '0:4'
        assert request['person_bbox'] == [100., 100., 200., 300.]
        assert request['selected_ball'] == dict(state='observed', x=150., y=110.)
        assert request['player_csv_sha256'] == digest(data['players'])
        assert request['ball_csv_sha256'] == digest(data['ball'])
        calls.append(deepcopy(request))
        if mutate is not None:
            mutate()
        return anatomical_record(request, wrist_protects=wrist_protects)
    return observe, calls


def test_current_original_frames_withhold_only_fifth_and_preserve_all_raw_inputs(tmp_path):
    data = replay(tmp_path)
    before = {path: path.read_bytes() for path in data['inputs']}
    original = read_rows(data['ball'])
    observe, calls = observer_for(data)
    output = tmp_path / 'published' / 'filtered'
    result = filter_ball_heads.run(data['players'], data['ball'], output,
                                   observer=observe, skip_context=True)
    filtered = read_rows(output / 'ball_tracks.csv')
    assert original_columns(filtered[:4]) == original[:4]
    assert list(filtered[4]) == list(original[4])+['head_filter_applied', 'head_filter_reason']
    expected = dict(original[4], state='unknown', x='', y='', confidence='',
                    head_filter_applied='1',
                    head_filter_reason='persistent_anatomical_head_attachment_suspect')
    assert filtered[4] == expected
    assert all(row['head_filter_applied'] == '0' and row['head_filter_reason'] == ''
               for row in filtered[:4])
    assert [request['source_frame'] for request in calls] == list(range(data['start'], data['start']+5))
    assert all(path.read_bytes() == payload for path, payload in before.items())
    assert not (output / 'control_context.json').exists()

    summary = read_json(output / 'summary.json')
    assert json.loads(json.dumps(result)) == summary
    for key in ('source', 'source_sha256', 'source_fps', 'source_start_frame', 'processed_frames',
                'cached_players_csv', 'model', 'model_sha256'):
        assert summary[key] == read_json(data['ball'].with_name('summary.json'))[key]
    assert summary['observed_frames'] == sum(row['state'] == 'observed' for row in filtered) == 4
    assert summary['state_counts'] == {'observed': 4, 'unknown': 1}
    assert summary['ball_tracks_sha256'] == digest(output / 'ball_tracks.csv')
    assert 'processing_fps' not in summary and 'wall_seconds' not in summary
    assert summary['upstream']['historical_timing'] == dict(wall_seconds=123.456, processing_fps=987.65)
    post = summary['postprocess']
    assert post['production_measurements'] is False
    assert post['withheld_frames'] == [data['start']+4]
    assert post['withheld_count'] == 1
    assert post['current_head_match_frames'] == list(range(data['start'], data['start']+5))
    for key, path in [('players_csv', data['players']), ('ball_csv', data['ball']),
                      ('players_summary', data['players'].with_name('summary.json')),
                      ('ball_summary', data['ball'].with_name('summary.json'))]:
        assert post['input_files'][key] == dict(path=str(path.resolve()), sha256=digest(path))
    audit = read_json(output / 'head_pose_audit.json')
    assert len(audit['frames']) == data['count']
    assert len(audit['changes']) == 1
    change = audit['changes'][0]
    assert change['source_frame'] == data['start']+4
    assert change['before'] == original[4] and change['after'] == filtered[4]
    assert change['guard']['applied'] is True
    assert change['guard']['pose_window_start_source_frame'] == data['start']
    assert change['guard']['pose_window_end_source_frame'] == data['start']+4
    assert change['guard']['pose_evidence']['model_sha256'] == POSE_MODEL_SHA256
    assert post['profile'] == json.loads(json.dumps(HeadPoseGuard.profile()))
    assert post['upstream_model_inventory'] == [
        dict(role='person', path=str(data['person_model'].resolve()), sha256=digest(data['person_model'])),
        dict(role='ball', path=str(data['ball_model'].resolve()), sha256=digest(data['ball_model']))]
    request_report = read_json(output / 'pose_request.json')
    assert request_report['cases'] == calls
    cache = read_json(output / 'pose_observations.json')
    assert cache['production_measurements'] is False
    assert cache['model_sha256'] == POSE_MODEL_SHA256
    assert cache['request_path'] == str((output / 'pose_request.json').resolve())
    assert cache['request_sha256'] == digest(output / 'pose_request.json')
    assert cache['code_sha256'] == digest(cache['code_path'])
    assert [item['case'] for item in cache['observations']] == calls
    for item, call in zip(cache['observations'], calls):
        frame = data['decoded'][call['source_frame']]
        assert item['frame_bgr_sha256'] == hashlib.sha256(frame.tobytes()).hexdigest()
        assert item['source_path'] == str(data['source'].resolve())
        assert item['source_sha256'] == digest(data['source'])
        assert item['decoded_fps'] == data['fps']
        assert item['opencv_position_before_read'] == call['source_frame']
        assert item['opencv_position_after_read'] == call['source_frame']+1


def test_current_wrist_protection_keeps_original_selected_csv(tmp_path):
    data = replay(tmp_path)
    observe, calls = observer_for(data, wrist_protects=True)
    output = tmp_path / 'wrist_protected'
    filter_ball_heads.run(data['players'], data['ball'], output, observer=observe, skip_context=True)
    filtered = read_rows(output / 'ball_tracks.csv')
    assert original_columns(filtered) == read_rows(data['ball'])
    assert all(row['head_filter_applied'] == '0' and row['head_filter_reason'] == '' for row in filtered)
    assert len(calls) == 5
    assert read_json(output / 'head_pose_audit.json')['changes'] == []


@pytest.mark.parametrize('interruption', ['cut', 'unknown_ball', 'missing_player'])
def test_current_cut_or_missing_evidence_cannot_bridge_the_warmup(tmp_path, interruption):
    data = replay(tmp_path, count=10, **{interruption:4})
    observe, calls = observer_for(data)
    output = tmp_path / 'fresh_windows'
    filter_ball_heads.run(data['players'], data['ball'], output, observer=observe, skip_context=True)
    original, filtered = read_rows(data['ball']), read_rows(output / 'ball_tracks.csv')
    changed = [index for index, (raw, current) in enumerate(zip(original, original_columns(filtered)))
               if raw != current]
    assert changed == ([8, 9] if interruption == 'cut' else [9])
    assert original_columns(filtered[:8]) == original[:8]
    assert [index for index, row in enumerate(filtered) if row['head_filter_applied'] == '1'] == changed
    assert len(calls) == (10 if interruption == 'cut' else 9)


def test_context_is_recomputed_against_new_csv_and_written_inside_new_output(tmp_path):
    data = replay(tmp_path)
    observe, _ = observer_for(data)
    calls = []
    def current_context(people, ball, model, output):
        people, ball, model, output = map(Path, (people, ball, model, output))
        calls.append((people, ball, model, output))
        assert read_rows(ball)[-1]['state'] == 'unknown'
        assert ball != data['ball'] and output.parent == ball.parent
        assert model == data['person_model']
        metadata = read_json(ball.with_name('summary.json'))
        report = dict(source_sha256=metadata['source_sha256'],
                      source_start_frame=metadata['source_start_frame'],
                      processed_frames=metadata['processed_frames'],
                      players_sha256=digest(people), ball_sha256=digest(ball), records=[])
        write_json(output, report)
        return report
    output = tmp_path / 'new_context'
    filter_ball_heads.run(data['players'], data['ball'], output, observer=observe,
                          context_builder=current_context)
    assert len(calls) == 1
    context = read_json(output / 'control_context.json')
    assert 'old_raw_context' not in context
    assert context['ball_sha256'] == digest(output / 'ball_tracks.csv') != digest(data['ball'])
    assert load_context(output / 'control_context.json', data['players'], output / 'ball_tracks.csv',
                        read_json(output / 'summary.json')) == {}


@pytest.mark.parametrize('fault', [
    'source_path', 'source_sha', 'source_bytes', 'missing_source_sha', 'window', 'fps', 'video_fps',
    'video_ends_early',
    'stride', 'cached_players', 'ball_row_gap', 'timestamp', 'duplicate_ball_row', 'outside_person_frame',
])
def test_incompatible_raw_inputs_fail_before_output_or_pose_calls(tmp_path, fault):
    data = replay(tmp_path)
    player_summary = data['players'].with_name('summary.json')
    ball_summary = data['ball'].with_name('summary.json')
    people, ball = read_json(player_summary), read_json(ball_summary)
    if fault == 'source_path':
        other = tmp_path / 'other.avi'
        other.write_bytes(data['source'].read_bytes())
        people['source'] = str(other.resolve())
    elif fault == 'source_sha':
        ball['source_sha256'] = '0'*64
    elif fault == 'source_bytes':
        data['source'].write_bytes(data['source'].read_bytes()+b'changed source bytes')
    elif fault == 'video_ends_early':
        writer = cv2.VideoWriter(str(data['source']), cv2.VideoWriter_fourcc(*'MJPG'),
                                 data['fps'], (400, 400))
        assert writer.isOpened()
        try:
            for _ in range(2):
                writer.write(np.zeros((400, 400, 3), np.uint8))
        finally:
            writer.release()
        people['source_sha256'] = ball['source_sha256'] = digest(data['source'])
    elif fault == 'missing_source_sha':
        people.pop('source_sha256')
    elif fault == 'window':
        people['source_start_frame'] += 1
    elif fault == 'fps':
        people['source_fps'] = 30.
    elif fault == 'video_fps':
        people['source_fps'] = ball['source_fps'] = 30.
        for path in (data['players'], data['ball']):
            rows = read_rows(path)
            for row in rows:
                row['time_seconds'] = str(int(row['source_frame'])/30.)
            write_rows(path, rows)
    elif fault == 'stride':
        people['stride'] = 2
    elif fault == 'cached_players':
        ball['cached_players_csv'] = str(tmp_path / 'other.csv')
    elif fault in ('ball_row_gap', 'timestamp', 'duplicate_ball_row'):
        rows = read_rows(data['ball'])
        if fault == 'ball_row_gap':
            rows.pop(2)
        elif fault == 'timestamp':
            rows[0]['time_seconds'] = '123.0'
        else:
            rows.insert(1, dict(rows[0]))
        write_rows(data['ball'], rows)
    else:
        rows = read_rows(data['players'])
        rows[-1]['source_frame'] = str(data['start']+data['count'])
        rows[-1]['time_seconds'] = str((data['start']+data['count'])/data['fps'])
        write_rows(data['players'], rows)
    write_json(player_summary, people)
    write_json(ball_summary, ball)
    output = tmp_path / 'unpublished' / 'filtered'
    with pytest.raises(ValueError):
        filter_ball_heads.run(data['players'], data['ball'], output,
                              observer=lambda *args: pytest.fail('Pose ran before source validation'),
                              skip_context=True)
    assert not output.exists()
    assert not output.parent.exists()


def test_existing_output_is_never_overwritten_or_used_for_inference(tmp_path):
    data = replay(tmp_path)
    output = tmp_path / 'existing'
    output.mkdir()
    marker = output / 'keep.txt'
    marker.write_bytes(b'Existing review output')
    with pytest.raises(FileExistsError):
        filter_ball_heads.run(data['players'], data['ball'], output,
                              observer=lambda *args: pytest.fail('Pose ran for existing output'),
                              skip_context=True)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == {'keep.txt': b'Existing review output'}


def test_csv_changed_during_observation_cannot_be_published(tmp_path):
    data = replay(tmp_path)
    mutated = False
    def change_once():
        nonlocal mutated
        if not mutated:
            data['ball'].write_bytes(data['ball'].read_bytes()+b'\n')
            mutated = True
    output = tmp_path / 'changed_while_running'
    # Keep the fake observer's request assertions on the initial binding only.
    def change_then_record(frame_bgr, request):
        change_once()
        return anatomical_record(request)
    with pytest.raises(ValueError):
        filter_ball_heads.run(data['players'], data['ball'], output,
                              observer=change_then_record, skip_context=True)
    assert mutated and not output.exists()


def test_saved_pose_cache_replays_the_same_current_decisions_without_observer(tmp_path):
    data = replay(tmp_path)
    observe, _ = observer_for(data)
    first, second = tmp_path / 'observed', tmp_path / 'reused'
    filter_ball_heads.run(data['players'], data['ball'], first, observer=observe, skip_context=True)
    report = filter_ball_heads.run(data['players'], data['ball'], second,
                                  pose_cache=first / 'pose_observations.json', skip_context=True)
    assert read_rows(second / 'ball_tracks.csv') == read_rows(first / 'ball_tracks.csv')
    assert report['postprocess']['production_measurements'] is False
    assert report['postprocess']['withheld_frames'] == [data['start']+4]
    assert report['postprocess']['withheld_count'] == 1


@pytest.mark.parametrize('fault', ['source_sha', 'model_sha', 'frame', 'decoded_pixels', 'input_csv'])
def test_stale_pose_cache_is_rejected_before_any_output(tmp_path, fault):
    data = replay(tmp_path)
    observe, _ = observer_for(data)
    first = tmp_path / 'observed'
    filter_ball_heads.run(data['players'], data['ball'], first, observer=observe, skip_context=True)
    cache_path = first / 'pose_observations.json'
    cache = read_json(cache_path)
    if fault == 'source_sha':
        cache['observations'][0]['source_sha256'] = '0'*64
    elif fault == 'model_sha':
        cache['model_sha256'] = '0'*64
    elif fault == 'frame':
        cache['observations'][0]['case']['source_frame'] += 1
    elif fault == 'decoded_pixels':
        cache['observations'][0]['frame_bgr_sha256'] = '0'*64
    else:
        rows = read_rows(data['ball'])
        rows[0]['raw_note'] = 'Changed upstream CSV'
        write_rows(data['ball'], rows)
    if fault != 'input_csv':
        write_json(cache_path, cache)
    output = tmp_path / 'unpublished' / fault
    with pytest.raises(ValueError):
        filter_ball_heads.run(data['players'], data['ball'], output,
                              pose_cache=cache_path, skip_context=True)
    assert not output.exists()
    assert not output.parent.exists()


def test_injected_observations_cannot_be_claimed_as_production(tmp_path):
    data = replay(tmp_path)
    observe, _ = observer_for(data)
    first = tmp_path / 'injected'
    filter_ball_heads.run(data['players'], data['ball'], first, observer=observe, skip_context=True)
    output = tmp_path / 'unpublished' / 'production'
    with pytest.raises(ValueError):
        filter_ball_heads.run(data['players'], data['ball'], output,
                              pose_cache=first / 'pose_observations.json',
                              require_production=True, skip_context=True)
    assert not output.exists()


def test_wrong_production_pose_asset_is_rejected_before_import_or_output(tmp_path, monkeypatch):
    data = replay(tmp_path)
    wrong_model = tmp_path / 'wrong-pose.pt'
    wrong_model.write_bytes(b'Wrong checkpoint; must not trigger any model loading')
    monkeypatch.setattr(filter_ball_heads, 'POSE_MODEL_PATH', wrong_model)
    import builtins
    original_import = builtins.__import__
    def no_model_import(name, *args, **kwargs):
        if name.split('.')[0] in {'ultralytics', 'torch'}:
            pytest.fail('Model package imported before checking the pinned pose asset')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_model_import)
    output = tmp_path / 'unpublished' / 'wrong_pose_asset'
    with pytest.raises(ValueError, match='[Pp]ose|[Mm]odel|[Cc]heckpoint'):
        filter_ball_heads.run(data['players'], data['ball'], output,
                              require_production=True, skip_context=True)
    assert not output.exists()
    assert not output.parent.exists()


@pytest.mark.parametrize('fault', ['person_model', 'ball_model', 'missing_person_sha',
                                   'missing_ball_sha', 'auxiliary_model'])
def test_upstream_model_provenance_is_verified_even_when_context_is_skipped(tmp_path, fault):
    data = replay(tmp_path)
    people_path, ball_path = (data['players'].with_name('summary.json'),
                              data['ball'].with_name('summary.json'))
    people, ball = read_json(people_path), read_json(ball_path)
    if fault == 'person_model':
        data['person_model'].write_bytes(b'Changed upstream person checkpoint')
    elif fault == 'ball_model':
        ball['model_sha256'] = '0'*64
    elif fault == 'missing_person_sha':
        people.pop('model_sha256')
    elif fault == 'missing_ball_sha':
        ball.pop('model_sha256')
    else:
        auxiliary = tmp_path / 'auxiliary.pt'
        auxiliary.write_bytes(b'Synthetic auxiliary provenance; never inference')
        ball['auxiliary_models'] = [dict(role='upstream_auxiliary', model=str(auxiliary.resolve()),
                                         sha256='0'*64)]
    write_json(people_path, people)
    write_json(ball_path, ball)
    output = tmp_path / 'unpublished' / 'models'
    with pytest.raises(ValueError, match='[Mm]odel|provenance'):
        filter_ball_heads.run(data['players'], data['ball'], output, skip_context=True,
                              observer=lambda *args: pytest.fail('Pose ran before upstream model validation'))
    assert not output.exists()
    assert not output.parent.exists()


def test_upstream_model_changed_during_observation_cannot_be_published(tmp_path):
    data = replay(tmp_path)
    calls = []
    def mutate_model(frame_bgr, request):
        calls.append(request['source_frame'])
        if len(calls) == 1:
            data['person_model'].write_bytes(b'Person checkpoint changed during postprocessing')
        return anatomical_record(request)
    output = tmp_path / 'changed_model'
    with pytest.raises(ValueError):
        filter_ball_heads.run(data['players'], data['ball'], output,
                              observer=mutate_model, skip_context=True)
    assert calls and not output.exists()


def test_optional_upstream_csv_hash_is_refreshed_for_filtered_cache(tmp_path):
    data = replay(tmp_path)
    path = data['ball'].with_name('summary.json')
    upstream = read_json(path)
    upstream['csv_sha256'] = digest(data['ball'])
    write_json(path, upstream)
    observe, _ = observer_for(data)
    output = tmp_path / 'csv_binding'
    summary = filter_ball_heads.run(data['players'], data['ball'], output,
                                    observer=observe, skip_context=True)
    assert summary['csv_sha256'] == summary['ball_tracks_sha256'] == digest(output / 'ball_tracks.csv')
    assert summary['csv_sha256'] != upstream['csv_sha256']
    assert read_json(path) == upstream
