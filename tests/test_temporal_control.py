"""Synthetic episodes validate causal guards, not camera/control accuracy on games."""
from copy import deepcopy
import json
import math

import pytest

from vision.possession import Possession
from vision.temporal_control import TEMPORAL_CONTROL_PROFILE, TemporalPossession


def person(track, foot, height=100., team='team_a', **extra):
    x, y = foot
    return dict(track_id=track, team=team, x1=x-.10*height, x2=x+.10*height,
                y1=y-height, y2=y, **extra)


def scene(step, *, foot=None, offset=(40., 0.), pan=(0., 0.), scale=1., angle=0., extras=None):
    """World motion plus a shared camera similarity, with independent witnesses."""
    if foot is None:
        foot = (200.+8.*step, 250.)
    cosine, sine = math.cos(angle), math.sin(angle)

    def camera(point):
        x, y = point
        return (scale*(cosine*x-sine*y)+pan[0], scale*(sine*x+cosine*y)+pan[1])

    players = [person('owner', camera(foot), 100.*scale, **(extras or {}))]
    for track, point in zip(('bg1', 'bg2', 'bg3', 'bg4'),
                            ((50., 50.), (650., 100.), (700., 700.), (50., 650.))):
        players.append(person(track, camera(point), 100.*scale))
    bx, by = camera((foot[0]+offset[0], foot[1]+offset[1]))
    return {'x': bx, 'y': by}, players


def update_episode(policy, frames):
    result = []
    for ball, players in frames:
        team, counts = policy.update(ball, players)
        result.append((team, deepcopy(policy.last), counts.copy()))
    return result


def test_frozen_profile_is_serializable_and_copied():
    profile = TemporalPossession.profile()
    assert json.loads(json.dumps(profile)) == TEMPORAL_CONTROL_PROFILE
    profile['motion_acquisition_radius'] = 99
    assert TemporalPossession.profile()['motion_acquisition_radius'] == .50


def test_co_moving_constant_offset_dribble_is_acquired_only_after_measured_motion():
    frames = [scene(i) for i in range(5)]
    baseline = update_episode(Possession(25), frames)
    assert all(team == 'unknown' for team, _, _ in baseline)
    outputs = update_episode(TemporalPossession(25), frames)
    assert [team for team, _, _ in outputs] == ['unknown', 'unknown', 'team_a', 'team_a', 'team_a']
    assert all(last['track_id'] == 'owner' for team, last, _ in outputs if team != 'unknown')
    assert outputs[2][1]['temporal_extension']
    assert outputs[2][1]['temporal_confirmation_recovered']
    assert outputs[2][1]['temporal_motion']['relative_path_heights'] == pytest.approx(0.)
    assert outputs[-1][2] == {'team_a': 3, 'team_b': 0, 'unknown': 2}


def test_baseline_core_stationary_contact_is_preserved_without_claiming_active_play():
    frames = [scene(0, offset=(0., 0.)) for _ in range(8)]
    baseline = update_episode(Possession(25), frames)
    temporal = update_episode(TemporalPossession(25), frames)
    assert [r[0] for r in temporal] == [r[0] for r in baseline]
    assert [r[2] for r in temporal] == [r[2] for r in baseline]
    assert all(not last['temporal_extension'] for _, last, _ in temporal)


def test_static_waiting_outside_core_gets_no_new_assignment():
    frames = [scene(0) for _ in range(12)]
    outputs = update_episode(TemporalPossession(25), frames)
    assert all(team == 'unknown' for team, _, _ in outputs)
    assert outputs[-1][1]['temporal_motion']['reason'] == 'insufficient_independent_motion'


@pytest.mark.parametrize('motion', ['pan', 'zoom', 'rotation', 'combined'])
def test_common_camera_motion_alone_never_unlocks_radius(motion):
    frames = []
    for i in range(8):
        frames.append(scene(0, pan=(7.*i, 3.*i) if motion in ('pan', 'combined') else (0., 0.),
                            scale=1.+.01*i if motion in ('zoom', 'combined') else 1.,
                            angle=.005*i if motion in ('rotation', 'combined') else 0.))
    outputs = update_episode(TemporalPossession(25), frames)
    assert all(team == 'unknown' for team, _, _ in outputs)
    assert outputs[-1][1]['temporal_motion']['reason'] == 'insufficient_independent_motion'


def test_real_dribble_with_pan_zoom_and_turn_uses_current_measured_owner():
    feet = [(200., 250.), (208., 250.), (216., 250.), (216., 258.), (216., 266.)]
    frames = [scene(i, foot=foot, pan=(5.*i, 2.*i), scale=1.+.01*i, angle=.003*i)
              for i, foot in enumerate(feet)]
    outputs = update_episode(TemporalPossession(25), frames)
    assert [r[0] for r in outputs] == ['unknown', 'unknown', 'team_a', 'team_a', 'team_a']
    assert all(r[1]['track_id'] == 'owner' for r in outputs[2:])


def test_current_strict_candidate_can_confirm_from_earlier_measured_joint_motion():
    frames = [scene(0), scene(1), scene(2, offset=(32., 0.))]
    baseline = update_episode(Possession(25), frames)
    assert baseline[-1][0] == 'unknown' and baseline[-1][1]['confirmation_frames'] == 1
    outputs = update_episode(TemporalPossession(25), frames)
    assert outputs[-1][0] == 'team_a'
    assert outputs[-1][1]['temporal_confirmation_recovered']
    assert outputs[-1][1]['confirmation_frames'] == 3
    assert outputs[0][1]['team'] == outputs[1][1]['team'] == 'unknown'


def test_pass_departure_is_not_ball_player_joint_motion_even_inside_wider_radius():
    frames = [scene(i, offset=(-20.+20.*i, 30.)) for i in range(3)]
    outputs = update_episode(TemporalPossession(25), frames)
    assert all(team == 'unknown' for team, _, _ in outputs)
    assert outputs[-1][1]['temporal_motion']['reason'] == 'ball_player_departure'


def test_moving_ball_beside_stationary_player_is_not_a_dribble():
    frames = [scene(0, offset=(30.+2.*i, 20.)) for i in range(3)]
    outputs = update_episode(TemporalPossession(25), frames)
    assert all(team == 'unknown' for team, _, _ in outputs)


def test_unreliable_or_insufficient_other_tracks_cannot_supply_camera_evidence():
    frames = []
    for i in range(5):
        ball, players = scene(i)
        frames.append((ball, players[:3]))  # only two independent witnesses
    outputs = update_episode(TemporalPossession(25), frames)
    assert all(team == 'unknown' for team, _, _ in outputs)
    assert outputs[-1][1]['temporal_motion']['reason'] == 'camera_motion_unresolved'
    frames = []
    for i in range(5):
        ball, players = scene(i)
        players[-1]['x1'] += 20.*i
        players[-1]['x2'] += 20.*i
        frames.append((ball, players))
    outputs = update_episode(TemporalPossession(25), frames)
    assert [r[0] for r in outputs] == ['unknown', 'unknown', 'team_a', 'team_a', 'team_a']


@pytest.mark.parametrize('veto', ['missing', 'invalid', 'cut', 'context', 'mixed', 'conflict', 'rival', 'players_missing'])
def test_current_missing_cut_or_veto_never_reuses_old_temporal_control(veto):
    p = TemporalPossession(25)
    update_episode(p, [scene(i) for i in range(3)])
    assert p.last['team'] == 'team_a'
    ball, players = scene(3)
    if veto == 'missing':
        ball = None
    elif veto == 'invalid':
        ball['x'] = float('nan')
    elif veto == 'context':
        players[0]['control_context'] = 'contested'
    elif veto == 'mixed':
        players[0].update(blue=.2, white=.6)
    elif veto == 'conflict':
        players[0]['raw_team'] = 'team_b'
    elif veto == 'rival':
        players.append(person('rival', (ball['x'], ball['y']+32.), team='team_b'))
    elif veto == 'players_missing':
        players = []
    assert p.update(ball, players, cut=veto == 'cut')[0] == 'unknown'
    assert p.last['track_id'] is None
    assert p.update(*scene(4))[0] == ('team_a' if veto == 'missing' else 'unknown')
    assert p.update(*scene(5))[0] == ('team_a' if veto in ('cut', 'missing') else 'unknown')
    assert p.update(*scene(6))[0] == 'team_a'


def test_temporal_release_is_bounded_when_independent_motion_stops():
    p = TemporalPossession(25)
    update_episode(p, [scene(i) for i in range(3)])
    assert p.last['team'] == 'team_a'
    outputs = update_episode(p, [scene(2) for _ in range(p.window+1)])
    assert outputs[-1][0] == 'unknown'
    assert outputs[-1][1]['temporal_motion']['reason'] == 'insufficient_independent_motion'


def test_causal_prefixes_and_saved_results_do_not_depend_on_future():
    frames = [scene(i) for i in range(8)]
    frames[4] = (None, frames[4][1])
    full = update_episode(TemporalPossession(25), frames)
    for length in range(1, len(frames)+1):
        assert update_episode(TemporalPossession(25), frames[:length]) == full[:length]
    assert [r[0] for r in full[:3]] == ['unknown', 'unknown', 'team_a']


@pytest.mark.parametrize('fps', [0, -1, float('nan'), float('inf')])
def test_invalid_fps_rejected(fps):
    with pytest.raises(ValueError):
        TemporalPossession(fps)


@pytest.mark.parametrize('gap_count', [1, 2])
def test_bounded_missing_slots_retain_measured_history_without_filling_current_ball(gap_count):
    p = TemporalPossession(25)
    outputs = update_episode(p, [scene(0), scene(1)])
    for i in range(2, 2+gap_count):
        ball, players = scene(i)
        assert p.update(None, players)[0] == 'unknown'
        assert p.last['reason'] == 'ball_missing'
        assert p.last['track_id'] is None
    assert p.update(*scene(2+gap_count))[0] == 'team_a'
    assert p.last['temporal_motion']['gaps'] == gap_count
    assert p.last['temporal_motion']['frames'] == 3
    assert p.last['track_id'] == 'owner'
    assert p.counts['team_a'] == 1
    assert outputs[0][0] == outputs[1][0] == 'unknown'


def test_gap_beyond_eighty_milliseconds_cannot_bridge_the_episode():
    p = TemporalPossession(25)
    update_episode(p, [scene(0), scene(1)])
    for i in (2, 3, 4):
        assert p.update(None, scene(i)[1])[0] == 'unknown'
    assert p.update(*scene(5))[0] == 'unknown'
    assert p.last['temporal_motion']['frames'] == 1


def test_measured_outside_observation_slot_can_be_bridged_but_not_assigned():
    p = TemporalPossession(25)
    update_episode(p, [scene(0), scene(1)])
    assert p.update(*scene(2, offset=(200., 0.)))[0] == 'unknown'
    assert p.last['track_id'] is None
    assert p.update(*scene(3))[0] == 'team_a'
    assert p.last['temporal_motion']['gaps'] == 1


def test_wider_observations_support_current_assignment_only_within_half_height():
    frames = [scene(i, foot=(200.+12.*i, 250.), offset=(offset, 0.))
              for i, offset in enumerate((69., 68., 60.))]
    outputs = update_episode(TemporalPossession(25), frames)
    assert [r[0] for r in outputs] == ['unknown', 'unknown', 'team_a']
    assert outputs[-1][1]['distance_ratio'] == pytest.approx(.50)
    p = TemporalPossession(25)
    outputs = update_episode(p, [scene(i, offset=(61., 0.)) for i in range(5)])
    assert all(r[0] == 'unknown' for r in outputs)
    assert outputs[-1][1]['temporal_motion']['supported']
    assert outputs[-1][1]['distance_ratio'] == pytest.approx(.51)


@pytest.mark.parametrize('veto', ['context', 'mixed', 'conflict', 'rival', 'unknown_team'])
def test_half_height_acquisition_keeps_all_existing_hard_vetoes(veto):
    p = TemporalPossession(25)
    for i in range(5):
        ball, players = scene(i, offset=(60., 0.))
        if veto == 'context':
            players[0]['control_context'] = 'contested'
        elif veto == 'mixed':
            players[0].update(blue=.2, white=.6)
        elif veto == 'conflict':
            players[0]['raw_team'] = 'team_b'
        elif veto == 'unknown_team':
            players[0]['team'] = 'unknown'
        elif veto == 'rival':
            players.append(person('rival', (ball['x'], ball['y']+52.), team='team_b'))
        assert p.update(ball, players)[0] == 'unknown'
        assert p.last['track_id'] is None


@pytest.mark.parametrize('veto', ['context', 'mixed', 'conflict', 'rival'])
def test_even_farther_vetoed_observation_cannot_be_bridged_as_a_distance_gap(veto):
    p = TemporalPossession(25)
    update_episode(p, [scene(0), scene(1)])
    ball, players = scene(2, offset=(200., 0.))
    if veto == 'context':
        players[0]['control_context'] = 'contested'
    elif veto == 'mixed':
        players[0].update(blue=.2, white=.6)
    elif veto == 'conflict':
        players[0]['raw_team'] = 'team_b'
    elif veto == 'rival':
        players.append(person('rival', (ball['x'], ball['y']+199.), team='team_b'))
    assert p.update(ball, players)[0] == 'unknown'
    assert p.update(*scene(3))[0] == 'unknown'
    assert p.last['temporal_motion']['frames'] == 1


def test_moving_witness_outlier_with_camera_pan_alone_does_not_create_dribble():
    frames = []
    for i in range(6):
        ball, players = scene(0, pan=(10.*i, 3.*i), scale=1.+.01*i, angle=.003*i)
        players[-1]['x1'] += 20.*i
        players[-1]['x2'] += 20.*i
        frames.append((ball, players))
    outputs = update_episode(TemporalPossession(25), frames)
    assert all(r[0] == 'unknown' for r in outputs)
    assert outputs[-1][1]['temporal_motion']['reason'] == 'insufficient_independent_motion'


def test_three_witnesses_need_strict_majority_of_all_available_tracks():
    frames = []
    # Three stationary witnesses support the true camera, but three independently
    # moving witnesses prevent it being a strict majority. The owner is excluded.
    for i in range(5):
        ball, players = scene(i)
        players.pop()
        players.extend([
            person('moving1', (850.+60.*i, 100.+10.*i)),
            person('moving2', (70.-30.*i, 850.+50.*i)),
            person('moving3', (900.-40.*i, 800.-60.*i)),
        ])
        frames.append((ball, players))
    outputs = update_episode(TemporalPossession(25), frames)
    assert all(r[0] == 'unknown' for r in outputs)
    assert outputs[-1][1]['temporal_motion']['reason'] == 'camera_motion_unresolved'

@pytest.mark.parametrize('veto', ['context', 'mixed', 'conflict', 'team_change'])
def test_owner_veto_metadata_during_missing_ball_slot_breaks_motion_episode(veto):
    p = TemporalPossession(25)
    update_episode(p, [scene(0), scene(1)])
    _, players = scene(2)
    if veto == 'context':
        players[0]['control_context'] = 'contested'
    elif veto == 'mixed':
        players[0].update(blue=.2, white=.6)
    elif veto == 'conflict':
        players[0]['raw_team'] = 'team_b'
    elif veto == 'team_change':
        players[0]['team'] = 'team_b'
    assert p.update(None, players)[0] == 'unknown'
    assert p.update(*scene(3))[0] == 'unknown'
    assert p.last['temporal_motion']['frames'] == 1


@pytest.mark.parametrize('veto', ['context', 'mixed', 'conflict', 'team_change'])
def test_non_nearest_owner_veto_during_outside_radius_slot_breaks_motion_episode(veto):
    p = TemporalPossession(25)
    update_episode(p, [scene(0), scene(1)])
    _, players = scene(2)
    if veto == 'context':
        players[0]['control_context'] = 'contested'
    elif veto == 'mixed':
        players[0].update(blue=.2, white=.6)
    elif veto == 'conflict':
        players[0]['raw_team'] = 'team_b'
    elif veto == 'team_change':
        players[0]['team'] = 'team_b'
    # Another, unvetoed player is nearest, and still outside the observation
    # radius. A distance gap must preserve the episode owner's known veto.
    ball = {'x': 500., 'y': 150.}
    assert p.update(ball, players)[0] == 'unknown'
    assert p.last['reason'] == 'ball_away_from_feet'
    assert p.update(*scene(3))[0] == 'unknown'
    assert p.last['temporal_motion']['frames'] == 1


@pytest.mark.parametrize('gap', ['missing', 'outside'])
@pytest.mark.parametrize('veto', ['context', 'mixed', 'conflict', 'team_change'])
def test_duplicate_owner_id_in_gap_cannot_hide_earlier_veto(gap, veto):
    p = TemporalPossession(25)
    update_episode(p, [scene(0), scene(1)])
    _, players = scene(2)
    clean_duplicate = players[0].copy()
    if veto == 'context':
        players[0]['control_context'] = 'contested'
    elif veto == 'mixed':
        players[0].update(blue=.2, white=.6)
    elif veto == 'conflict':
        players[0]['raw_team'] = 'team_b'
    elif veto == 'team_change':
        players[0]['team'] = 'team_b'
    # The later duplicate must not overwrite the earlier owner's veto.
    players.append(clean_duplicate)
    ball = None if gap == 'missing' else {'x': 500., 'y': 150.}
    assert p.update(ball, players)[0] == 'unknown'
    assert p.last['reason'] == ('ball_missing' if gap == 'missing' else 'ball_away_from_feet')
    assert p.update(*scene(3))[0] == 'unknown'
    assert p.last['temporal_motion']['frames'] == 1
