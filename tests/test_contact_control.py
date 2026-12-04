"""Synthetic V3 guard checks; these do not establish game-video accuracy."""
from collections import Counter
from copy import deepcopy
import hashlib
import inspect
import json
import math
from pathlib import Path

import pytest

from vision.contact_control import ContactTemporalPossession
from vision.possession import Possession
from vision.temporal_control import TemporalPossession


def person(track, foot, height=100., team='team_a', **extra):
    x, y = foot
    return dict(track_id=track, team=team, x1=x-.10*height, x2=x+.10*height,
                y1=y-height, y2=y, **extra)


def scene(step=0, *, foot=None, offset=(16., 0.), pan=(0., 0.), scale=1., angle=0.):
    if foot is None:
        foot = (200.+4.*step, 250.)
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


def test_profile_is_serializable_copied_and_binds_actual_v2_dependency():
    profile = ContactTemporalPossession.profile()
    original = json.loads(json.dumps(profile))
    dependency = Path(inspect.getfile(TemporalPossession)).resolve()
    digest = hashlib.sha256(dependency.read_bytes()).hexdigest()
    assert digest in json.dumps(original).lower()
    assert dependency in [Path(path).resolve() for path in ContactTemporalPossession.policy_dependencies()]
    nested = next((value for value in profile.values() if isinstance(value, dict)), None)
    assert nested is not None
    nested['_mutation_probe'] = True
    profile.clear()
    assert ContactTemporalPossession.profile() == original


def test_slow_measured_contact_can_acquire_after_two_frames_only():
    frames = [scene(i) for i in range(2)]
    assert [r[0] for r in episode(Possession(25), frames)] == ['unknown', 'unknown']
    assert [r[0] for r in episode(TemporalPossession(25), frames)] == ['unknown', 'unknown']
    outputs = episode(ContactTemporalPossession(25), frames)
    assert [r[0] for r in outputs] == ['unknown', 'team_a']
    assert outputs[-1][1]['track_id'] == 'owner'
    assert outputs[-1][2] == {'team_a': 1, 'team_b': 0, 'unknown': 1}


def test_stationary_recipient_can_confirm_slow_ball_receiving_contact():
    frames = [scene(foot=(200., 250.), offset=(20.-4.*i, 0.)) for i in range(2)]
    outputs = episode(ContactTemporalPossession(25), frames)
    assert [r[0] for r in outputs] == ['unknown', 'team_a']
    assert outputs[-1][1]['track_id'] == 'owner'


@pytest.mark.parametrize('height_offset', [0., -10.])
def test_fast_ball_crossing_foot_or_airborne_near_foot_is_not_fast_contact(height_offset):
    frames = [scene(foot=(200., 250.), offset=(x, height_offset)) for x in (-14., 14.)]
    outputs = episode(ContactTemporalPossession(25), frames)
    assert [r[0] for r in outputs] == ['unknown', 'unknown']
    assert all(r[1]['track_id'] is None for r in outputs)


def test_static_waiting_does_not_gain_fast_contact_but_baseline_remains_preserved():
    frames = [scene(0) for _ in range(5)]
    baseline = episode(Possession(25), frames)
    outputs = episode(ContactTemporalPossession(25), frames)
    assert [r[0] for r in outputs] == [r[0] for r in baseline]
    assert [r[0] for r in outputs[:2]] == ['unknown', 'unknown']


def test_camera_only_pan_zoom_rotation_does_not_gain_fast_contact():
    frames = [scene(0, pan=(10.*i, 3.*i), scale=1.+.01*i, angle=.003*i) for i in range(2)]
    assert [r[0] for r in episode(ContactTemporalPossession(25), frames)] == ['unknown', 'unknown']


def test_real_contact_with_camera_motion_uses_current_measured_owner():
    frames = [scene(i, pan=(10.*i, 3.*i), scale=1.+.01*i, angle=.003*i) for i in range(2)]
    outputs = episode(ContactTemporalPossession(25), frames)
    assert [r[0] for r in outputs] == ['unknown', 'team_a']
    assert outputs[-1][1]['track_id'] == 'owner'


def test_insufficient_camera_witnesses_cannot_fast_confirm_contact():
    frames = [(ball, players[:3]) for ball, players in (scene(i) for i in range(2))]
    assert [r[0] for r in episode(ContactTemporalPossession(25), frames)] == ['unknown', 'unknown']


def test_one_moving_camera_witness_outlier_does_not_prevent_real_contact():
    frames = []
    for i in range(2):
        ball, players = scene(i)
        players[-1]['x1'] += 20.*i
        players[-1]['x2'] += 20.*i
        frames.append((ball, players))
    assert [r[0] for r in episode(ContactTemporalPossession(25), frames)] == ['unknown', 'team_a']


@pytest.mark.parametrize('missing_slots', [1, 2])
def test_bounded_missing_ball_slots_never_receive_a_contact_verdict(missing_slots):
    p = ContactTemporalPossession(25)
    assert p.update(*scene(0))[0] == 'unknown'
    for i in range(1, missing_slots+1):
        assert p.update(None, scene(i)[1])[0] == 'unknown'
        assert p.last['track_id'] is None
        assert p.last['reason'] == 'ball_missing'
    assert p.update(*scene(missing_slots+1))[0] == 'team_a'
    assert p.last['track_id'] == 'owner'
    assert p.counts['team_a'] == 1
    assert p.counts['unknown'] == missing_slots+1


def test_contact_pair_older_than_twelve_hundredths_second_cannot_fast_confirm():
    p = ContactTemporalPossession(25)
    p.update(*scene(0))
    for i in range(1, 4):
        assert p.update(None, scene(i)[1])[0] == 'unknown'
    assert p.update(*scene(4))[0] == 'unknown'


def test_measured_noncontact_breaks_contact_episode():
    p = ContactTemporalPossession(25)
    p.update(*scene(0))
    assert p.update(*scene(1, offset=(80., 0.)))[0] == 'unknown'
    assert p.update(*scene(2))[0] == 'unknown'


@pytest.mark.parametrize('veto', ['context', 'mixed', 'conflict', 'unknown_team', 'rival', 'duplicate_owner'])
def test_current_contact_keeps_all_context_team_and_rival_vetoes(veto):
    p = ContactTemporalPossession(25)
    p.update(*scene(0))
    ball, players = scene(1)
    if veto == 'context':
        players[0]['control_context'] = 'contested'
    elif veto == 'mixed':
        players[0].update(blue=.2, white=.6)
    elif veto == 'conflict':
        players[0]['raw_team'] = 'team_b'
    elif veto == 'unknown_team':
        players[0]['team'] = 'unknown'
    elif veto == 'rival':
        players.append(person('rival', (ball['x'], ball['y']+8.), team='team_b'))
    elif veto == 'duplicate_owner':
        players.append(players[0].copy())
    assert p.update(ball, players)[0] == 'unknown'
    assert p.last['track_id'] is None
    followup = p.update(*scene(2))[0]
    # The independent baseline accepts duplicate rows as the same candidate;
    # its third measured support must still retain output priority.
    assert followup == ('team_a' if veto == 'duplicate_owner' else 'unknown')
    if veto == 'duplicate_owner':
        assert p.last['control_source'] == 'baseline'


@pytest.mark.parametrize('veto', ['context', 'mixed', 'conflict', 'team_change', 'duplicate_owner'])
def test_known_owner_veto_during_missing_ball_cannot_be_bridged(veto):
    p = ContactTemporalPossession(25)
    p.update(*scene(0))
    _, players = scene(1)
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
    assert p.update(*scene(2))[0] == 'unknown'


def test_cut_never_fast_confirms_from_the_prior_contact():
    p = ContactTemporalPossession(25)
    p.update(*scene(0))
    assert p.update(*scene(1), cut=True)[0] == 'unknown'
    assert p.last['track_id'] is None


@pytest.mark.parametrize('ball', [None, {'x': float('nan'), 'y': 250.}])
def test_current_ball_measurement_is_mandatory(ball):
    p = ContactTemporalPossession(25)
    p.update(*scene(0))
    assert p.update(ball, scene(1)[1])[0] == 'unknown'
    assert p.last['track_id'] is None


def test_two_actual_contacts_must_belong_to_same_person_and_team():
    for changed_field, changed_value in [('track_id', 'new_owner'), ('team', 'team_b')]:
        p = ContactTemporalPossession(25)
        p.update(*scene(0))
        ball, players = scene(1)
        players[0][changed_field] = changed_value
        assert p.update(ball, players)[0] == 'unknown'


def test_two_close_contacts_do_not_globally_lower_confirmation_radius():
    frames = [scene(i, offset=(30., 0.)) for i in range(2)]
    assert [r[0] for r in episode(ContactTemporalPossession(25), frames)] == ['unknown', 'unknown']


def test_v2_additions_are_retained_when_baseline_has_no_current_owner():
    frames = [scene(i, foot=(200.+8.*i, 250.), offset=(40., 0.)) for i in range(5)]
    baseline = episode(Possession(25), frames)
    v2 = episode(TemporalPossession(25), frames)
    outputs = episode(ContactTemporalPossession(25), frames)
    assert all(r[0] == 'unknown' for r in baseline)
    assert [r[0] for r in outputs] == [r[0] for r in v2]
    assert [r[1]['track_id'] for r in outputs] == [r[1]['track_id'] for r in v2]


def test_every_baseline_assigned_current_owner_is_preserved_and_counts_are_actual_emissions():
    frames = [scene(0, offset=(0., 0.)) for _ in range(3)]
    frames += [scene(0, offset=(0., 32.)), (None, scene(1)[1])]
    frames += [scene(i, offset=(16., 0.)) for i in range(2, 7)]
    frames += [scene(i, offset=(-14.+28.*(i % 2), -10.)) for i in range(7, 11)]
    baseline = episode(Possession(25), frames)
    outputs = episode(ContactTemporalPossession(25), frames)
    emitted = Counter()
    for base, output in zip(baseline, outputs):
        emitted[output[0]] += 1
        assert output[2] == {key: emitted[key] for key in ('team_a', 'team_b', 'unknown')}
        if base[0] != 'unknown':
            assert output[0] == base[0]
            assert output[1]['track_id'] == base[1]['track_id']
    assert sum(outputs[-1][2].values()) == len(frames)


def test_causal_prefixes_and_saved_results_cannot_depend_on_future():
    frames = [scene(i) for i in range(6)]
    frames[3] = (None, frames[3][1])
    full = episode(ContactTemporalPossession(25), frames)
    for length in range(1, len(frames)+1):
        assert episode(ContactTemporalPossession(25), frames[:length]) == full[:length]
    assert full[0][1]['team'] == 'unknown'
    assert full[1][1]['track_id'] == 'owner'


@pytest.mark.parametrize('fps', [0, -1, float('nan'), float('inf')])
def test_invalid_fps_is_rejected(fps):
    with pytest.raises(ValueError):
        ContactTemporalPossession(fps)


def test_subthreshold_ball_jitter_does_not_fast_confirm_stationary_contact():
    frames = [scene(foot=(200., 250.), offset=(20.-i, 0.)) for i in range(2)]
    outputs = episode(ContactTemporalPossession(25), frames)
    assert [r[0] for r in outputs] == ['unknown', 'unknown']
    assert outputs[-1][1]['contact_evidence']['reason'] == 'contact_ball_motion_insufficient'


def test_camera_only_motion_with_independently_moving_witness_remains_unknown():
    frames = []
    for i in range(2):
        ball, players = scene(0, pan=(10.*i, 3.*i), scale=1.+.01*i, angle=.003*i)
        players[-1]['x1'] += 20.*i
        players[-1]['x2'] += 20.*i
        frames.append((ball, players))
    outputs = episode(ContactTemporalPossession(25), frames)
    assert [r[0] for r in outputs] == ['unknown', 'unknown']
    assert outputs[-1][1]['contact_evidence']['reason'] == 'contact_ball_motion_insufficient'
