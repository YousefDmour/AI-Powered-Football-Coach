"""Synthetic anchored-continuity checks; these do not validate game accuracy."""
from collections import Counter
from copy import deepcopy
import hashlib
import inspect
import json
import math
from pathlib import Path

import pytest

from vision.continuity_control import ConfirmedOwnerPossession
from vision.possession import Possession
from vision.temporal_control import TemporalPossession


def person(track, foot, height=100., team='team_a', **extra):
    x, y = foot
    return dict(track_id=track, team=team, x1=x-.10*height, x2=x+.10*height,
                y1=y-height, y2=y, **extra)


def scene(step=0, *, foot=None, offset=(50., 0.), pan=(0., 0.), scale=1., angle=0.):
    if foot is None:
        foot = (200.+8.*step, 250.)
    cosine, sine = math.cos(angle), math.sin(angle)

    def camera(point):
        x, y = point
        return (scale*(cosine*x-sine*y)+pan[0], scale*(sine*x+cosine*y)+pan[1])

    players = [person('owner', camera(foot), 100.*scale)]
    for track, point in zip(('bg1', 'bg2', 'bg3', 'bg4'),
                            ((50., 50.), (650., 100.), (700., 700.), (50., 650.))):
        players.append(person(track, camera(point), 100.*scale))
    bx, by = camera((foot[0]+offset[0], foot[1]+offset[1]))
    return {'x': bx, 'y': by}, players


def episode(policy, frames):
    results = []
    for ball, players in frames:
        team, counts = policy.update(ball, players)
        results.append((team, deepcopy(policy.last), counts.copy()))
    return results


def anchored_frames(end=6):
    return [scene(i, offset=(0., 0.)) for i in range(3)] + [scene(i) for i in range(3, end)]


def anchored_policy():
    p = ConfirmedOwnerPossession(25)
    outputs = episode(p, anchored_frames())
    assert outputs[2][0] == 'team_a'
    assert outputs[-1][0] == 'team_a'
    return p


def test_profile_is_copied_serializable_and_binds_frozen_dependencies():
    profile = ConfirmedOwnerPossession.profile()
    saved = json.loads(json.dumps(profile))
    paths = [Path(inspect.getfile(cls)).resolve() for cls in (Possession, TemporalPossession)]
    declared = [Path(path).resolve() for path in ConfirmedOwnerPossession.policy_dependencies()]
    for path in paths:
        assert path in declared
        assert hashlib.sha256(path.read_bytes()).hexdigest() in json.dumps(profile).lower()
    nested = next(value for value in profile.values() if isinstance(value, dict))
    nested['_mutation_probe'] = True
    profile.clear()
    assert ConfirmedOwnerPossession.profile() == saved


def test_motion_cannot_acquire_any_owner_without_standard_confirmation():
    frames = [scene(i) for i in range(8)]
    assert all(r[0] == 'unknown' for r in episode(Possession(25), frames))
    outputs = episode(ConfirmedOwnerPossession(25), frames)
    assert all(r[0] == 'unknown' and r[1]['track_id'] is None for r in outputs)


def test_standard_confirmed_owner_can_continue_with_current_measured_joint_motion():
    frames = anchored_frames()
    baseline = episode(Possession(25), frames)
    outputs = episode(ConfirmedOwnerPossession(25), frames)
    assert baseline[2][0] == 'team_a'
    assert all(r[0] == 'unknown' for r in baseline[3:])
    assert outputs[-1][0] == 'team_a'
    assert outputs[-1][1]['track_id'] == 'owner'


def test_unconfirmed_different_nearby_player_cannot_take_the_anchor():
    p = anchored_policy()
    for i in range(6, 10):
        ball, players = scene(i)
        players[0].update(track_id='unconfirmed_rival', team='team_b')
        assert p.update(ball, players)[0] == 'unknown'
        assert p.last['track_id'] is None
    for i in range(10, 13):
        assert p.update(*scene(i))[0] == 'unknown'


def test_extension_outputs_do_not_refresh_standard_anchor_expiry():
    p = ConfirmedOwnerPossession(25)
    outputs = episode(p, anchored_frames(35))
    assert outputs[2][0] == 'team_a'
    assert outputs[5][0] == outputs[31][0] == 'team_a'
    assert outputs[33][0] == outputs[34][0] == 'unknown'
    assert outputs[33][1]['track_id'] is None


def test_only_a_new_standard_confirmation_can_restore_an_expired_anchor():
    p = ConfirmedOwnerPossession(25)
    episode(p, anchored_frames(35))
    assert p.last['team'] == 'unknown'
    for i in range(35, 38):
        p.update(*scene(i, offset=(0., 0.)))
    assert p.last['team'] == 'team_a'
    for i in range(38, 41):
        p.update(*scene(i))
    assert p.last['team'] == 'team_a'
    assert p.last['track_id'] == 'owner'


@pytest.mark.parametrize('missing_slots', [1, 2])
def test_bounded_missing_ball_gap_never_gets_a_control_verdict(missing_slots):
    p = anchored_policy()
    for i in range(6, 6+missing_slots):
        assert p.update(None, scene(i)[1])[0] == 'unknown'
        assert p.last['track_id'] is None
        assert p.last['reason'] == 'ball_missing'
    assert p.update(*scene(6+missing_slots))[0] == 'team_a'
    assert p.last['track_id'] == 'owner'


def test_missing_gap_beyond_eighty_milliseconds_breaks_motion_episode():
    p = anchored_policy()
    for i in range(6, 9):
        assert p.update(None, scene(i)[1])[0] == 'unknown'
    assert p.update(*scene(9))[0] == 'unknown'


@pytest.mark.parametrize('invalid', ['missing_ball', 'invalid_ball', 'missing_owner', 'invalid_owner'])
def test_extension_needs_current_valid_ball_and_current_person(invalid):
    p = anchored_policy()
    ball, players = scene(6)
    if invalid == 'missing_ball':
        ball = None
    elif invalid == 'invalid_ball':
        ball['x'] = float('nan')
    elif invalid == 'missing_owner':
        players = players[1:]
    elif invalid == 'invalid_owner':
        players[0]['y1'] = players[0]['y2']
    assert p.update(ball, players)[0] == 'unknown'
    assert p.last['track_id'] is None


@pytest.mark.parametrize('veto', ['cut', 'context', 'mixed', 'conflict', 'team_change', 'unknown_team', 'rival'])
def test_cut_or_known_current_veto_resets_anchor_until_standard_confirmation(veto):
    p = anchored_policy()
    ball, players = scene(6)
    if veto == 'context':
        players[0]['control_context'] = 'contested'
    elif veto == 'mixed':
        players[0].update(blue=.2, white=.6)
    elif veto == 'conflict':
        players[0]['raw_team'] = 'team_b'
    elif veto == 'team_change':
        players[0]['team'] = 'team_b'
    elif veto == 'unknown_team':
        players[0]['team'] = 'unknown'
    elif veto == 'rival':
        players.append(person('rival', (ball['x'], ball['y']+42.), team='team_b'))
    assert p.update(ball, players, cut=veto == 'cut')[0] == 'unknown'
    for i in range(7, 10):
        assert p.update(*scene(i))[0] == 'unknown'
        assert p.last['track_id'] is None


@pytest.mark.parametrize('veto', ['context', 'mixed', 'conflict', 'team_change', 'duplicate_owner'])
def test_known_owner_veto_in_missing_ball_slot_cannot_be_bridged(veto):
    p = anchored_policy()
    _, players = scene(6)
    if veto == 'context':
        players[0]['control_context'] = 'contested'
    elif veto == 'mixed':
        players[0].update(blue=.2, white=.6)
    elif veto == 'conflict':
        players[0]['raw_team'] = 'team_b'
    elif veto == 'team_change':
        players[0]['team'] = 'team_b'
    elif veto == 'duplicate_owner':
        clean = players[0].copy()
        players[0]['control_context'] = 'contested'
        players.append(clean)
    assert p.update(None, players)[0] == 'unknown'
    for i in range(7, 10):
        assert p.update(*scene(i))[0] == 'unknown'


def test_current_nearest_safe_candidate_must_be_the_exact_anchor():
    p = anchored_policy()
    ball, players = scene(6)
    players.append(person('other_same_team', (ball['x'], ball['y'])))
    assert p.update(ball, players)[0] == 'unknown'
    assert p.last['track_id'] is None


def test_current_radius_stays_bounded_at_half_player_height():
    allowed = anchored_policy()
    assert allowed.update(*scene(6, offset=(60., 0.)))[0] == 'team_a'
    outside = anchored_policy()
    assert outside.update(*scene(6, offset=(61., 0.)))[0] == 'unknown'
    assert outside.last['track_id'] is None


def test_fast_pass_departure_is_not_continuity_even_with_current_ball_in_radius():
    p = ConfirmedOwnerPossession(25)
    episode(p, [scene(i, offset=(0., 0.)) for i in range(3)])
    frames = [scene(3+i, foot=(260.+20.*i, 250.), offset=(offset, 0.))
              for i, offset in enumerate((20., 40., 60.))]
    outputs = episode(p, frames)
    assert outputs[-1][0] == 'unknown'
    assert outputs[-1][1]['track_id'] is None


def test_net_drift_rejects_consistent_relative_departure_inside_current_radius():
    p = ConfirmedOwnerPossession(25)
    episode(p, [scene(i, offset=(0., 0.)) for i in range(3)])
    frames = [scene(3+i, foot=(260.+20.*i, 250.), offset=(offset, 0.))
              for i, offset in enumerate((20., 35., 50.))]
    assert episode(p, frames)[-1][0] == 'unknown'


def test_bounded_dribble_oscillation_uses_net_drift_instead_of_cumulative_relative_path():
    p = ConfirmedOwnerPossession(25)
    episode(p, [scene(i, offset=(0., 0.)) for i in range(3)])
    frames = [scene(3+i, foot=(260.+20.*i, 250.), offset=(offset, 0.))
              for i, offset in enumerate((50., 65.5, 50.))]
    outputs = episode(p, frames)
    assert outputs[-1][0] == 'team_a'
    assert outputs[-1][1]['track_id'] == 'owner'


def test_camera_only_motion_never_extends_stationary_waiting():
    p = ConfirmedOwnerPossession(25)
    episode(p, [scene(0, offset=(0., 0.)) for _ in range(3)])
    frames = [scene(0, pan=(10.*i, 3.*i), scale=1.+.01*i, angle=.003*i)
              for i in range(3, 9)]
    assert all(r[0] == 'unknown' for r in episode(p, frames))


def test_real_continuity_with_camera_motion_uses_current_measured_owner():
    p = ConfirmedOwnerPossession(25)
    frames = [scene(i, offset=(0. if i < 3 else 50., 0.),
                    pan=(10.*i, 3.*i), scale=1.+.01*i, angle=.003*i) for i in range(6)]
    outputs = episode(p, frames)
    assert outputs[-1][0] == 'team_a'
    assert outputs[-1][1]['track_id'] == 'owner'


def test_insufficient_camera_witnesses_cannot_extend_control():
    p = ConfirmedOwnerPossession(25)
    episode(p, [scene(i, offset=(0., 0.)) for i in range(3)])
    frames = [(ball, players[:3]) for ball, players in (scene(i) for i in range(3, 8))]
    assert all(r[0] == 'unknown' for r in episode(p, frames))


def test_every_standard_current_owner_is_preserved_with_counts_of_final_emissions():
    frames = anchored_frames(9)
    frames += [(None, scene(9)[1])]
    frames += [scene(i, offset=(0., 0.)) for i in range(10, 14)]
    frames += [scene(14, offset=(0., 32.))]
    baseline = episode(Possession(25), frames)
    outputs = episode(ConfirmedOwnerPossession(25), frames)
    emitted = Counter()
    for base, result in zip(baseline, outputs):
        emitted[result[0]] += 1
        assert result[2] == {key: emitted[key] for key in ('team_a', 'team_b', 'unknown')}
        if base[0] != 'unknown':
            assert result[0] == base[0]
            assert result[1]['track_id'] == base[1]['track_id']
    assert sum(outputs[-1][2].values()) == len(frames)


def test_causal_prefixes_and_saved_results_do_not_depend_on_future():
    frames = anchored_frames(9)
    frames[6] = (None, frames[6][1])
    full = episode(ConfirmedOwnerPossession(25), frames)
    for length in range(1, len(frames)+1):
        assert episode(ConfirmedOwnerPossession(25), frames[:length]) == full[:length]
    assert full[0][1]['team'] == 'unknown'
    assert full[2][1]['track_id'] == 'owner'


@pytest.mark.parametrize('fps', [0, -1, float('nan'), float('inf')])
def test_invalid_fps_is_rejected(fps):
    with pytest.raises(ValueError):
        ConfirmedOwnerPossession(fps)


def test_baseline_priority_does_not_renew_anchor_through_duplicate_owner_veto():
    p = anchored_policy()
    ball, players = scene(6, offset=(0., 0.))
    vetoed_duplicate = players[0].copy()
    vetoed_duplicate['control_context'] = 'contested'
    players.append(vetoed_duplicate)
    # The standard policy takes its nearest, clean row and still confirms this
    # frame. Preserve that output, while refusing an anchor with known ambiguity.
    assert p.update(ball, players)[0] == 'team_a'
    assert p.last['track_id'] == 'owner'
    assert p.last['control_source'] == 'baseline'
    for i in range(7, 10):
        assert p.update(*scene(i))[0] == 'unknown'
        assert p.last['track_id'] is None
