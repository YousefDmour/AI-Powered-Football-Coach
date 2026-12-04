"""Synthetic current/past post-gap geometry, not visual possession accuracy."""
from copy import deepcopy
import hashlib
import json

import pytest

from tests.test_continuity_control import scene
from vision.continuity_control import ConfirmedOwnerPossession
from vision.reacquisition_control import ReacquisitionControl


def update(policy,number,offset=(0.,0.),**kwargs):
    return policy.update(*scene(number,offset=offset),**kwargs)


def ready():
    p=ReacquisitionControl(25)
    for i in range(3):update(p,i)
    assert p.last['team']=='team_a'
    return p


def test_profile_binds_the_unchanged_shadow_and_exact_dependencies():
    profile=ReacquisitionControl.profile();json.dumps(profile,allow_nan=False)
    assert profile['version']=='postgap_retained_radius_separation_v3'
    assert profile['composed_shadow_profile']==ConfirmedOwnerPossession.profile()
    for path in ReacquisitionControl.policy_dependencies():
        assert profile['dependency_module_sha256']['vision/'+path.name]==hashlib.sha256(path.read_bytes()).hexdigest()
    profile['composed_shadow_profile'].clear()
    assert ReacquisitionControl.profile()['composed_shadow_profile']==ConfirmedOwnerPossession.profile()


def test_retained_wide_baseline_owner_is_withheld_on_first_two_postgap_observations_only():
    p=ready();p.update(None,scene(3)[1])
    for number in (4,5):
        assert update(p,number,(40.,0.))[0]=='unknown'
        assert p.last['guarded_shadow_team']=='team_a' and p.last['guarded_shadow_track_id']=='owner'
        assert p.last['track_id'] is None and p.last['reason']=='postgap_ball_separation'
        evidence=p.last['reacquisition_evidence']
        assert evidence['radial_distance_increase']==pytest.approx(.30)
        assert evidence['postgap_observation']==number-3
    assert update(p,6,(40.,0.))[0]=='team_a'
    assert p.last['guard_abstained'] is False


def test_strong_fresh_current_acquisition_is_kept_even_after_large_radial_increase():
    p=ready();p.update(None,scene(3)[1])
    assert update(p,4,(30.,0.))[0]=='team_a'  # radius .20 is still a fresh narrow acquisition
    assert p.last['guard_abstained'] is False
    assert p.last['reacquisition_evidence']['reason']=='preserve_fresh_current_assessment'


def test_small_radial_change_after_gap_keeps_retained_current_owner():
    p=ready();assert update(p,3,(36.,0.))[0]=='team_a'
    p.update(None,scene(4)[1])
    for number,offset in [(5,40.),(6,41.)]:
        assert update(p,number,(offset,0.))[0]=='team_a'
        assert p.last['reacquisition_evidence']['radial_distance_increase']<.16
        assert p.last['guard_abstained'] is False



@pytest.mark.parametrize('offset,veto',[(36.,False),(36.1,True)])
def test_radial_threshold_is_strict_and_uses_the_single_owner_foot_box_metric(offset,veto):
    p=ready();update(p,3,(20.,0.))  # pre-gap radius .10, not foot-centre distance .20
    p.update(None,scene(4)[1]);update(p,5,(offset,0.))
    evidence=p.last['reacquisition_evidence']
    assert evidence['pregap_distance_ratio']==pytest.approx(.10)
    assert p.last['guard_abstained'] is veto


def test_v4_measured_motion_continuity_is_preserved_after_a_gap():
    p=ready()
    for i in range(3,6):update(p,i,(50.,0.))
    assert p.last['control_source']=='continuity'
    p.update(None,scene(6)[1])
    assert update(p,7,(50.,0.))[0]=='team_a'
    assert p.last['control_source']=='continuity'
    assert p.last['reacquisition_evidence']['reason']=='preserve_nonbaseline_shadow'
    assert p.last['guard_abstained'] is False


@pytest.mark.parametrize('invalid',[None,{'x':float('nan'),'y':250},{'x':-1,'y':250},{'y':250}])
def test_missing_and_invalid_ball_create_gap_but_never_an_assignment(invalid):
    p=ready()
    assert p.update(invalid,scene(3)[1])[0]=='unknown'
    assert p.last['track_id'] is None
    assert update(p,4,(40.,0.))[0]=='unknown'
    assert p.last['guard_abstained'] is True


def test_no_actual_pregap_measurement_cannot_create_positive_separation_evidence():
    p=ReacquisitionControl(25)
    p.update(None,scene(0)[1]);update(p,1,(40.,0.))
    assert p.last['guard_abstained'] is False
    assert p.last['reacquisition_evidence']['available'] is False


def test_reference_expires_after_fixed_source_frame_age_and_a_cut_clears_it():
    p=ready()
    for i in range(3,9):p.update(None,scene(i)[1])
    update(p,9,(40.,0.))
    assert p.last['guard_abstained'] is False
    assert p.last['reacquisition_evidence']['reason']=='pregap_reference_expired'
    assert p.last['reacquisition_evidence']['reference_age_frames']==7
    other=ready();other.update(None,scene(3)[1]);update(other,4,(40.,0.),cut=True)
    assert other.last['guard_abstained'] is False
    assert other.last['reacquisition_evidence']['reason']=='no_pending_gap_reference'


@pytest.mark.parametrize('change',['different_track','different_team','duplicate_prior','invalid_prior_geometry'])
def test_same_unique_valid_owner_reference_is_required_for_positive_veto(change):
    p=ReacquisitionControl(25)
    for i in range(2):update(p,i)
    ball,people=scene(2,offset=(0.,0.))
    if change=='different_track':people[0]['track_id']='prior'
    elif change=='different_team':people[0]['team']='team_b'
    elif change=='duplicate_prior':people.append(deepcopy(people[0]))
    else:people[0]['y1']=people[0]['y2']
    p.update(ball,people);p.update(None,scene(3)[1]);update(p,4,(40.,0.))
    assert p.last['guard_abstained'] is False
    assert p.last['reacquisition_evidence']['available'] is False


def test_current_duplicate_owner_does_not_become_positive_separation_evidence():
    p=ready();p.update(None,scene(3)[1]);ball,people=scene(4,offset=(40.,0.))
    people.append(deepcopy(people[0]));p.update(ball,people)
    assert p.last['guard_abstained'] is False
    assert p.last['reacquisition_evidence']['reason']=='same_owner_reference_unavailable'


def test_new_gap_uses_the_latest_actual_measurement_not_an_older_reference():
    p=ready();p.update(None,scene(3)[1]);update(p,4,(40.,0.))
    p.update(None,scene(5)[1])
    assert update(p,6,(40.,0.))[0]=='team_a'
    assert p.last['reacquisition_evidence']['radial_distance_increase']==pytest.approx(0.)


def test_final_counters_and_shadow_anchors_are_independent_and_exact():
    p=ReacquisitionControl(25);shadow=ConfirmedOwnerPossession(25)
    frames=[(*scene(i,offset=(0.,0.)),False) for i in range(3)]
    frames+=[(None,scene(3)[1],False)]+[(*scene(i,offset=(40.,0.)),False) for i in range(4,7)]
    totals=dict(team_a=0,team_b=0,unknown=0)
    for ball,people,cut in frames:
        shadow.update(ball,deepcopy(people),cut=cut)
        team,counts=p.update(ball,deepcopy(people),cut=cut);totals[team]+=1
        assert counts==totals
        assert p._shadow.last==shadow.last and p._shadow.counts==shadow.counts
        assert team=='unknown' or (team==shadow.last['team'] and p.last['track_id']==shadow.last['track_id'])
    assert totals==dict(team_a=2,team_b=0,unknown=5)


def test_a_later_gap_or_observation_cannot_change_any_prefix_decision():
    prefix=[(*scene(i,offset=(0.,0.)),False) for i in range(3)]+[(None,scene(3)[1],False)]
    future=[(*scene(i,offset=(40.,0.)),False) for i in range(4,7)]
    def replay(frames):
        p=ReacquisitionControl(25);outputs=[]
        for ball,people,cut in frames:
            outputs.append((p.update(ball,deepcopy(people),cut=cut),deepcopy(p.last)))
        return outputs
    assert replay(prefix)==replay(prefix+future)[:len(prefix)]
