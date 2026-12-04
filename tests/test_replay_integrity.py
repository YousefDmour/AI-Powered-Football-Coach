"""Replay integrity when sources change or current detections are empty."""
import hashlib
import json

import pytest

from vision.validation import validate_cache
from vision.video_dashboard import load_timeline


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replay(tmp_path, *, geometry=True, player_rows=(), ball_rows=None):
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'fixed source bytes for metadata integrity checks')
    player_dir, ball_dir = tmp_path / 'players', tmp_path / 'ball'
    player_dir.mkdir()
    ball_dir.mkdir()
    players, balls = player_dir / 'tracks.csv', ball_dir / 'ball_tracks.csv'
    fields = ['source_frame', 'time_seconds', 'track_id', 'team']
    if geometry:
        fields += ['x1', 'y1', 'x2', 'y2']
    players.write_text(','.join(fields) + '\n' + ''.join(player_rows), encoding='utf-8')
    ball_rows = ball_rows if ball_rows is not None else [
        '0,0,observed,100,100\n',
        '1,0.04,unknown,,\n',
        '2,0.08,observed,100,100\n',
    ]
    balls.write_text('source_frame,time_seconds,state,x,y\n' + ''.join(ball_rows), encoding='utf-8')
    metadata = dict(source=str(source), source_sha256=_digest(source), source_fps=25,
                    source_start_frame=0, processed_frames=3)
    (player_dir / 'summary.json').write_text(json.dumps(dict(metadata, stride=1)), encoding='utf-8')
    (ball_dir / 'summary.json').write_text(
        json.dumps(dict(metadata, cached_players_csv=str(players))), encoding='utf-8')
    return source, players, balls


def test_source_replacement_at_the_same_path_invalidates_cached_players(tmp_path):
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'original video')
    metadata = dict(source=str(source), source_sha256=_digest(source),
                    source_start_frame=20, processed_frames=100)
    validate_cache(metadata, source, 25, 30)
    assert source.read_bytes() == b'original video'
    source.write_bytes(b'replaced video at the same path')
    with pytest.raises(ValueError, match='source hash mismatch'):
        validate_cache(metadata, source, 25, 30)
    assert source.read_bytes() == b'replaced video at the same path'


def test_supplied_hash_requires_a_verifiable_source(tmp_path):
    source = tmp_path / 'missing.mp4'
    metadata = dict(source=str(source), source_sha256='a' * 64, processed_frames=3)
    with pytest.raises(ValueError, match='unavailable for hash verification'):
        validate_cache(metadata, source, 0, 3)
    assert not source.exists()


def test_player_and_ball_hash_disagreement_rejects_otherwise_matching_window(tmp_path):
    source, players, balls = _replay(tmp_path)
    ball_metadata = json.loads(balls.with_name('summary.json').read_text(encoding='utf-8'))
    ball_metadata['source_sha256'] = hashlib.sha256(b'different video').hexdigest()
    balls.with_name('summary.json').write_text(json.dumps(ball_metadata), encoding='utf-8')
    original = source.read_bytes()
    with pytest.raises(ValueError, match='source hashes differ'):
        load_timeline(players, balls)
    assert source.read_bytes() == original


def test_empty_current_schema_emits_explicit_unresolved_control_for_every_frame(tmp_path):
    source, players, balls = _replay(tmp_path)
    contents = {path: path.read_bytes() for path in (source, players, balls)}
    timeline = load_timeline(players, balls)
    assert timeline['possession_method'] == 'causal_visible_foot_control'
    estimates = [frame['possession'] for frame in timeline['frames']]
    assert [estimate['reason'] for estimate in estimates] == [
        'players_missing', 'ball_missing', 'players_missing',
    ]
    for count, estimate in enumerate(estimates, 1):
        assert estimate['team'] == 'unknown' and estimate['track_id'] is None
        assert estimate['frames'] == {'team_a': 0, 'team_b': 0, 'unknown': count}
        assert estimate['control_coverage'] == 0
        assert estimate['share_of_confirmed'] == {'team_a': None, 'team_b': None}
    assert all(path.read_bytes() == content for path, content in contents.items())


def test_empty_legacy_schema_remains_a_legacy_timeline(tmp_path):
    _, players, balls = _replay(tmp_path, geometry=False)
    timeline = load_timeline(players, balls)
    assert timeline['possession_method'] is None
    assert all('possession' not in frame for frame in timeline['frames'])
    assert len(timeline['frames']) == 3


def test_valid_nonempty_current_replay_keeps_prior_control_behavior(tmp_path):
    rows = [f'{n},{n/25},player,team_a,90,0,110,100\n' for n in range(3)]
    balls = [f'{n},{n/25},observed,100,100\n' for n in range(3)]
    source, players, balls_csv = _replay(tmp_path, player_rows=rows, ball_rows=balls)
    contents = {path: path.read_bytes() for path in (source, players, balls_csv)}
    timeline = load_timeline(players, balls_csv)
    assert [frame['possession']['team'] for frame in timeline['frames']] == [
        'unknown', 'unknown', 'team_a',
    ]
    assert timeline['frames'][-1]['possession']['track_id'] == 'player'
    assert timeline['frames'][-1]['possession']['frames'] == {
        'team_a': 1, 'team_b': 0, 'unknown': 2,
    }
    assert all(path.read_bytes() == content for path, content in contents.items())
