"""Synthetic V2 gap rearming; these tests do not establish match accuracy."""
from copy import deepcopy
import hashlib
import json

import pytest

from tests.test_continuity_control import scene
from vision.continuity_control import ConfirmedOwnerPossession
from vision.guarded_control import GuardedControl


def record(policy, frames):
    output=[]
    for ball, people, cut in frames:
        team,counts=policy.update(ball,deepcopy(people),cut=cut)
        output.append((team,deepcopy(policy.last),counts.copy()))
    return output


def held(step, **camera):
    return (*scene(step,offset=(0.,0.),**camera),False)


def ready():
    policy=GuardedControl(25)
    assert record(policy,[held(i) for i in range(3)])[-1][0]=='team_a'
    return policy


def test_profile_is_a_copied_complete_shadow_and_dependency_commitment():
    expected=GuardedControl.profile()
    json.dumps(expected,allow_nan=False)
    assert expected['version']=='consecutive_measurement_rearm_v2'
    for path in GuardedControl.policy_dependencies():
        assert expected['dependency_module_sha256']['vision/'+path.name]==hashlib.sha256(path.read_bytes()).hexdigest()
    assert expected['composed_shadow_profile']==ConfirmedOwnerPossession.profile()
    changed=GuardedControl.profile();changed['composed_shadow_profile'].clear()
    assert GuardedControl.profile()==expected


def test_guard_never_acquires_a_shadow_unconfirmed_nearby_player():
    frames=[(*scene(i,offset=(50.,0.)),False) for i in range(12)]
    assert all(row[0]=='unknown' for row in record(GuardedControl(25),frames))


@pytest.mark.parametrize('invalid',[None,{'x':float('nan'),'y':250},{'x':-1,'y':250},{'y':250}])
def test_gap_or_invalid_current_ball_never_emits_and_requires_three_fresh_measurements(invalid):
    policy=ready()
    assert policy.update(invalid,scene(3)[1])[0]=='unknown'
    for i in (4,5):
        assert policy.update(*scene(i,offset=(0.,0.)))[0]=='unknown'
        assert policy.last['track_id'] is None
    assert policy.update(*scene(6,offset=(0.,0.)))[0]=='team_a'
    assert policy.last['track_id']=='owner'


def test_cut_starts_a_new_run_at_one():
    policy=ready()
    ball,people=scene(10,offset=(0.,0.),pan=(200.,50.))
    assert policy.update(ball,people,cut=True)[0]=='unknown'
    assert policy.last['consecutive_measured_ball_frames']==1
    assert policy.update(*scene(11,offset=(0.,0.),pan=(200.,50.)))[0]=='unknown'
    assert policy.update(*scene(12,offset=(0.,0.),pan=(200.,50.)))[0]=='team_a'


def test_large_preceding_detector_jump_cannot_become_a_motion_veto():
    policy=ready()
    assert policy.update({'x':1000.,'y':1000.},scene(3)[1])[0]=='unknown'
    assert policy.update(*scene(4,offset=(0.,0.)))[0]=='team_a'
    assert policy.last['guard_abstained'] is False
    assert policy.last['guard_reason'] is None
    assert 'departure_evidence' not in policy.last


def test_motion_alone_is_not_filtered_when_current_shadow_assignment_is_valid():
    policy=ready()
    assert policy.update(*scene(3,offset=(30.,0.)))[0]=='team_a'
    assert policy.last['guard_reason'] is None


@pytest.mark.parametrize('camera',[dict(pan=(90.,20.)),dict(scale=1.08,pan=(90.,20.))])
def test_shared_camera_translation_or_zoom_preserves_current_shadow_assignment(camera):
    policy=ready()
    assert policy.update(*scene(3,offset=(0.,0.),**camera))[0]=='team_a'
    assert policy.last['guard_abstained'] is False


def test_no_current_unique_owner_geometry_cannot_receive_an_assignment():
    policy=ready();ball,people=scene(3,offset=(0.,0.))
    people.append(deepcopy(people[0]))
    assert policy.update(ball,people)[0]=='unknown'
    assert policy.last['track_id'] is None
    assert policy.last['guard_reason']=='current_owner_geometry_unresolved'


def test_current_missing_owner_is_not_filled_from_previous_frame():
    policy=ready();ball,people=scene(3,offset=(0.,0.))
    assert policy.update(ball,people[1:])[0]=='unknown'
    assert policy.last['track_id'] is None


def test_final_counters_and_shadow_state_are_separate_and_exact():
    frames=[held(i) for i in range(3)]+[(None,scene(3)[1],False)]+[held(i) for i in range(4,7)]
    policy=GuardedControl(25);baseline=ConfirmedOwnerPossession(25)
    counts=dict(team_a=0,team_b=0,unknown=0)
    for ball,people,cut in frames:
        expected=baseline.update(ball,deepcopy(people),cut=cut)
        team,actual=policy.update(ball,deepcopy(people),cut=cut)
        counts[team]+=1
        assert actual==counts
        assert policy._shadow.last==baseline.last
        assert policy._shadow.counts==baseline.counts
        assert team=='unknown' or (team==expected[0] and policy.last['track_id']==baseline.last['track_id'])
    assert counts==dict(team_a=2,team_b=0,unknown=5)


def test_prefix_outputs_do_not_depend_on_later_camera_motion_or_ball_observation():
    prefix=[held(i) for i in range(4)]
    future=[(*scene(4,offset=(30.,0.),pan=(90.,0.)),False),(None,scene(5)[1],False),held(6)]
    assert record(GuardedControl(25),prefix)==record(GuardedControl(25),prefix+future)[:len(prefix)]
