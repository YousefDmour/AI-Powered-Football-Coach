"""Causal, measured-only recovery over validated baseline anchors."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from vision.anchored_candidate_recovery028 import AnchoredCandidateRecovery


def candidate(x, y=100.0, confidence=.8, width=10.0, height=10.0, **extra):
    return dict(bbox=[x-width/2, y-height/2, x+width/2, y+height/2], confidence=confidence, **extra)


def observed(x, y=100.0, confidence=.8, **extra):
    return dict(state='observed', x=x, y=y, confidence=confidence,
                bbox=[x-5, y-5, x+5, y+5], origin='frozen_baseline', **extra)


def missing(**extra):
    return dict(state='unknown', x=None, y=None, confidence=None, bbox=None, origin=None, **extra)


def seed(policy, *, start=0, x=100.0, step=10.0, confidence=.8):
    for n in range(start, start+2):
        point=x+(n-start)*step
        baseline=observed(point, confidence=confidence)
        assert policy.update(n, baseline, [candidate(point)], [candidate(point)], []) is baseline


def test_import_and_profile_are_lightweight_json_safe_and_fresh():
    root=Path(__file__).resolve().parents[1]
    process=subprocess.run([sys.executable, '-B', '-c',
        "import sys; import vision.anchored_candidate_recovery028; assert 'torch' not in sys.modules; assert 'ultralytics' not in sys.modules"],
        cwd=root, capture_output=True, text=True)
    assert process.returncode==0, process.stderr
    a=AnchoredCandidateRecovery(25).profile()
    b=AnchoredCandidateRecovery(25).profile()
    assert isinstance(a, dict) and a==b and a is not b
    json.dumps(a, allow_nan=False)
    a['test_mutation']=[]
    assert 'test_mutation' not in AnchoredCandidateRecovery(25).profile()


@pytest.mark.parametrize('fps', [0, -1, True, False, None, '25', float('nan'), float('inf')])
def test_invalid_source_fps_rejected(fps):
    with pytest.raises((ValueError, TypeError)):
        AnchoredCandidateRecovery(fps)


def test_existing_observed_row_preserves_exact_object_all_fields_and_inputs():
    policy=AnchoredCandidateRecovery(25)
    for n in range(8):
        baseline=observed(100+n*10, nested={'original': [n]}, candidate_count=17, head_filter_applied='0')
        primary=[candidate(100+n*10, extra={'kept': [1]})]
        secondary=[candidate(101+n*10)]
        snapshot=deepcopy((baseline, primary, secondary))
        assert policy.update(n, baseline, primary, secondary, []) is baseline
        assert (baseline, primary, secondary)==snapshot


def test_recovery_requires_two_consecutive_corroborated_baseline_observations():
    policy=AnchoredCandidateRecovery(25)
    first=missing()
    assert policy.update(0, first, [candidate(100)], [candidate(100)], []) is first
    baseline=observed(110)
    assert policy.update(1, baseline, [candidate(110)], [candidate(110)], []) is baseline
    gap=missing()
    assert policy.update(2, gap, [candidate(120)], [candidate(120)], []) is gap
    baseline=observed(130)
    policy.update(3, baseline, [candidate(130)], [candidate(130)], [])
    policy.update(4, observed(140), [candidate(140)], [candidate(140)], [])
    result=policy.update(5, missing(), [candidate(150)], [candidate(150)], [])
    assert result['state']=='observed' and result['x']==150


def test_returned_point_is_exact_stronger_current_measurement_not_prediction_or_average():
    policy=AnchoredCandidateRecovery(25)
    seed(policy)
    primary=[candidate(119, confidence=.5)]
    secondary=[candidate(121, confidence=.4)]
    baseline=missing(nested={'unchanged': [2]})
    snapshot=deepcopy((baseline, primary, secondary))
    result=policy.update(2, baseline, primary, secondary, [])
    assert result['state']=='observed'
    assert (result['x'], result['y'])==(119, 100)
    assert result['x']!=120
    assert result['bbox']==primary[0]['bbox'] and result['confidence']==.5
    assert (baseline, primary, secondary)==snapshot


@pytest.mark.parametrize('primary_conf,secondary_conf,expected_x', [(.3,.3,119),(.3,.4,121),(.4,.3,119)])
def test_stronger_current_box_wins_and_exact_ties_choose_960(primary_conf, secondary_conf, expected_x):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    result=policy.update(2, missing(), [candidate(119,confidence=primary_conf)], [candidate(121,confidence=secondary_conf)], [])
    assert result['state']=='observed' and result['x']==expected_x


def test_equal_current_pair_strength_uses_stable_960_input_order():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    primary=[candidate(118,confidence=.4), candidate(122,confidence=.4)]
    result=policy.update(2, missing(), primary, [candidate(120,confidence=.3)], [])
    assert result['state']=='observed' and result['bbox']==primary[0]['bbox']


@pytest.mark.parametrize('fps,maximum_age', [(25,6), (50,12), (12.5,3)])
def test_recovery_never_refreshes_baseline_anchors_and_expires_at_time_boundary(fps, maximum_age):
    policy=AnchoredCandidateRecovery(fps); seed(policy)
    for n in range(2, maximum_age+2):
        point=100+10*n
        result=policy.update(n, missing(), [candidate(point)], [candidate(point)], [])
        assert result['state']=='observed', (fps,n)
    n=maximum_age+2
    baseline=missing()
    assert policy.update(n, baseline, [candidate(100+10*n)], [candidate(100+10*n)], []) is baseline


@pytest.mark.parametrize('which', ['primary', 'secondary', 'both'])
def test_missing_current_scale_does_not_reuse_older_candidates(which):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    baseline=missing()
    primary=[] if which in ('primary','both') else [candidate(120)]
    secondary=[] if which in ('secondary','both') else [candidate(120)]
    assert policy.update(2, baseline, primary, secondary, []) is baseline
    result=policy.update(3, missing(), [candidate(130)], [candidate(130)], [])
    assert result['state']=='observed' and result['x']==130


def test_source_gap_discards_pre_gap_anchors_and_current_observation_can_restart():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    baseline=missing()
    assert policy.update(4, baseline, [candidate(140)], [candidate(140)], []) is baseline
    assert policy.update(5, missing(), [candidate(150)], [candidate(150)], [])['state']=='unknown'
    policy.update(6, observed(160), [candidate(160)], [candidate(160)], [])
    policy.update(7, observed(170), [candidate(170)], [candidate(170)], [])
    assert policy.update(8, missing(), [candidate(180)], [candidate(180)], [])['state']=='observed'


def test_scene_cut_observation_starts_one_point_history_only():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    current=observed(120)
    assert policy.update(2, current, [candidate(120)], [candidate(120)], [], cut=True) is current
    unknown=missing()
    assert policy.update(3, unknown, [candidate(130)], [candidate(130)], []) is unknown
    policy.update(4, observed(140), [candidate(140)], [candidate(140)], [])
    policy.update(5, observed(150), [candidate(150)], [candidate(150)], [])
    assert policy.update(6, missing(), [candidate(160)], [candidate(160)], [])['state']=='observed'


def test_current_head_veto_is_preserved_and_clears_anchor_history():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    baseline=missing(head_filter_applied='1', head_filter_reason='persistent_anatomical_head_attachment_suspect')
    assert policy.update(2, baseline, [candidate(120)], [candidate(120)], [], head_veto=True) is baseline
    next_missing=missing()
    assert policy.update(3, next_missing, [candidate(130)], [candidate(130)], []) is next_missing


@pytest.mark.parametrize('frame', [True, False, -1, 1.5, '2', None, float('nan'), float('inf')])
def test_invalid_source_frame_indices_are_rejected(frame):
    policy=AnchoredCandidateRecovery(25)
    with pytest.raises((ValueError, TypeError)):
        policy.update(frame, missing(), [], [], [])


def test_duplicate_or_backward_source_index_is_rejected():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    for frame in (1,0):
        with pytest.raises((ValueError, TypeError)):
            policy.update(frame, missing(), [], [], [])

@pytest.mark.parametrize('a,b,accepted', [(.12,.2,True),(.2,.12,True),(.119,.8,False),(.8,.119,False),(.199,.199,False)])
def test_current_pair_confidence_gates_are_inclusive(a,b,accepted):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    baseline=missing()
    result=policy.update(2, baseline, [candidate(120,confidence=a)], [candidate(120,confidence=b)], [])
    assert (result['state']=='observed') is accepted
    if not accepted: assert result is baseline


@pytest.mark.parametrize('confidence,accepted', [(.2,True),(.199,False),(.8,True)])
def test_baseline_anchor_confidence_is_independent_of_candidate_confidence(confidence,accepted):
    policy=AnchoredCandidateRecovery(25)
    seed(policy,confidence=confidence)
    result=policy.update(2, missing(), [candidate(120)], [candidate(120)], [])
    assert (result['state']=='observed') is accepted


@pytest.mark.parametrize('separation,accepted', [(8,True),(8.001,False)])
def test_current_pair_center_agreement_boundary(separation,accepted):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    a=candidate(120-separation/2,confidence=.4,width=30,height=30)
    b=candidate(120+separation/2,confidence=.3,width=30,height=30)
    result=policy.update(2,missing(),[a],[b],[])
    assert (result['state']=='observed') is accepted


@pytest.mark.parametrize('iou,accepted', [(.4,True),(.401,True),(.399,False)])
def test_current_pair_iou_boundary(iou,accepted):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    # Same centers and heights: the first box is contained in the wider one.
    a=candidate(120,confidence=.4,width=10,height=10)
    b=candidate(120,confidence=.3,width=10/iou,height=10)
    result=policy.update(2,missing(),[a],[b],[])
    assert (result['state']=='observed') is accepted


@pytest.mark.parametrize('offset,accepted', [(8,True),(8.001,False)])
def test_baseline_anchor_point_must_match_both_scale_centers(offset,accepted):
    policy=AnchoredCandidateRecovery(25)
    policy.update(0,observed(100),[candidate(100)],[candidate(100)],[])
    current=observed(110)
    a=candidate(110-offset,width=30,height=30)
    b=candidate(118-offset,width=30,height=30)
    assert policy.update(1,current,[a],[b],[]) is current
    result=policy.update(2,missing(),[candidate(120)],[candidate(120)],[])
    assert (result['state']=='observed') is accepted


@pytest.mark.parametrize('step,accepted', [(85,True),(85.001,False)])
def test_measured_baseline_anchor_step_boundary(step,accepted):
    policy=AnchoredCandidateRecovery(25); seed(policy,step=step)
    point=100+2*step
    result=policy.update(2,missing(),[candidate(point)],[candidate(point)],[])
    assert (result['state']=='observed') is accepted


@pytest.mark.parametrize('residual,accepted', [(20,True),(20.001,False)])
def test_current_projection_is_only_a_bounded_gate(residual,accepted):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    point=120+residual
    result=policy.update(2,missing(),[candidate(point)],[candidate(point)],[])
    assert (result['state']=='observed') is accepted
    if accepted: assert result['x']==point


@pytest.mark.parametrize('distance,accepted', [(85,True),(85.001,False)])
def test_last_anchor_distance_for_one_frame_does_not_hide_inside_prediction_tolerance(distance,accepted):
    policy=AnchoredCandidateRecovery(25); seed(policy,step=85)
    point=185+distance
    result=policy.update(2,missing(),[candidate(point)],[candidate(point)],[])
    assert (result['state']=='observed') is accepted


@pytest.mark.parametrize('distance,accepted', [(170,True),(170.001,False)])
def test_last_anchor_distance_caps_at_two_frame_motion_even_when_anchor_age_is_two(distance,accepted):
    policy=AnchoredCandidateRecovery(25); seed(policy,step=80)
    gap=missing()
    assert policy.update(2,gap,[],[],[]) is gap
    point=180+distance
    result=policy.update(3,missing(),[candidate(point)],[candidate(point)],[])
    assert (result['state']=='observed') is accepted


@pytest.mark.parametrize('other,accepted', [(140,True),(140.001,False)])
def test_complete_pair_cluster_diameter_boundary(other,accepted):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    primary=[candidate(120,confidence=.4,width=6,height=6),candidate(other,confidence=.4,width=6,height=6)]
    secondary=deepcopy(primary)
    result=policy.update(2,missing(),primary,secondary,[])
    assert (result['state']=='observed') is accepted
    if accepted: assert result['x']==120


def test_connected_chain_of_pair_representatives_is_not_a_single_complete_cluster():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    primary=[candidate(x,confidence=.4,width=6,height=6) for x in (120,135,150)]
    baseline=missing()
    assert policy.update(2,baseline,primary,deepcopy(primary),[]) is baseline


def test_duplicate_boxes_for_one_ball_are_not_treated_as_distinct_distant_pairs():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    a=[candidate(119,confidence=.4),candidate(120,confidence=.35),candidate(121,confidence=.3)]
    b=[candidate(120,confidence=.3),candidate(121,confidence=.25)]
    result=policy.update(2,missing(),a,b,[])
    assert result['state']=='observed' and result['x']==119


def test_distant_qualifying_pair_vetoes_even_if_it_is_outside_the_motion_gate():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    a=[candidate(120,confidence=.4),candidate(500,confidence=.4)]
    baseline=missing()
    assert policy.update(2,baseline,a,deepcopy(a),[]) is baseline


@pytest.mark.parametrize('kind', ['nan_box','inf_box','bool_box','str_box','negative_box','reversed_box','empty_box','nan_conf','bool_conf','str_conf','high_conf','low_conf'])
def test_any_invalid_current_candidate_fails_closed_instead_of_silently_keeping_a_good_pair(kind):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    invalid=candidate(130)
    if kind=='nan_box': invalid['bbox'][0]=float('nan')
    elif kind=='inf_box': invalid['bbox'][1]=float('inf')
    elif kind=='bool_box': invalid['bbox'][0]=True
    elif kind=='str_box': invalid['bbox'][0]='125'
    elif kind=='negative_box': invalid['bbox'][0]=-1
    elif kind=='reversed_box': invalid['bbox']=[130,95,120,105]
    elif kind=='empty_box': invalid['bbox']=[]
    elif kind=='nan_conf': invalid['confidence']=float('nan')
    elif kind=='bool_conf': invalid['confidence']=True
    elif kind=='str_conf': invalid['confidence']='.8'
    elif kind=='high_conf': invalid['confidence']=1.1
    elif kind=='low_conf': invalid['confidence']=-.1
    baseline=missing()
    assert policy.update(2,baseline,[candidate(120),invalid],[candidate(120)],[]) is baseline


@pytest.mark.parametrize('field,value', [('x',float('nan')),('y',float('inf')),('x',True),('x','110'),('confidence',True),('confidence','0.8'),('confidence',1.1),('confidence',float('nan'))])
def test_invalid_observed_anchor_is_preserved_but_cannot_support_recovery(field,value):
    policy=AnchoredCandidateRecovery(25)
    policy.update(0,observed(100),[candidate(100)],[candidate(100)],[])
    baseline=observed(110); baseline[field]=value
    assert policy.update(1,baseline,[candidate(110)],[candidate(110)],[]) is baseline
    unknown=missing()
    assert policy.update(2,unknown,[candidate(120)],[candidate(120)],[]) is unknown


def test_observed_baseline_with_box_not_containing_its_point_cannot_create_an_anchor():
    policy=AnchoredCandidateRecovery(25)
    policy.update(0,observed(100),[candidate(100)],[candidate(100)],[])
    baseline=observed(110); baseline['bbox']=[400,400,410,410]
    assert policy.update(1,baseline,[candidate(110)],[candidate(110)],[]) is baseline
    unknown=missing()
    assert policy.update(2,unknown,[candidate(120)],[candidate(120)],[]) is unknown

@pytest.mark.parametrize('relative_x,relative_y,blocked', [(.25,.1,True),(.75,.1,True),(.5,0,True),(.5,.18,True),(.249,.1,False),(.751,.1,False),(.5,-.001,False),(.5,.181,False)])
def test_current_person_head_zone_boundaries(relative_x,relative_y,blocked):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    left,top=120-relative_x*40,100-relative_y*100
    people=[dict(x1=left,y1=top,x2=left+40,y2=top+100,track_id='0:4')]
    baseline=missing()
    result=policy.update(2,baseline,[candidate(120)],[candidate(120)],people)
    assert (result['state']=='unknown') is blocked
    if blocked: assert result is baseline


def test_either_scale_center_in_head_zone_excludes_pair_even_when_stronger_is_outside():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    people=[dict(x1=110,y1=90,x2=150,y2=190)]
    baseline=missing()
    assert policy.update(2,baseline,[candidate(119,confidence=.5)],[candidate(121,confidence=.3)],people) is baseline


def test_head_pair_is_excluded_before_ambiguity_check_and_separate_safe_pair_can_recover():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    people=[dict(x1=100,y1=90,x2=140,y2=190)]
    primary=[candidate(120,confidence=.7,width=6,height=6),candidate(134,confidence=.4,width=6,height=6)]
    secondary=deepcopy(primary)
    result=policy.update(2,missing(),primary,secondary,people)
    assert result['state']=='observed' and result['x']==134


def test_true_held_ball_baseline_in_head_zone_is_never_removed_and_cannot_be_used_as_head_anchor():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    people=[dict(x1=100,y1=90,x2=140,y2=190)]
    baseline=observed(120,held_ball=True,nested={'preserve':['throw-in']})
    snapshot=deepcopy(baseline)
    assert policy.update(2,baseline,[candidate(120)],[candidate(120)],people) is baseline
    assert baseline==snapshot
    unknown=missing()
    assert policy.update(3,unknown,[candidate(130)],[candidate(130)],[]) is unknown


@pytest.mark.parametrize('kind', ['none','missing_key','zero_width','reversed','negative','bool','str','nan','nonmapping'])
def test_invalid_current_person_evidence_fails_closed(kind):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    people=[dict(x1=500,y1=500,x2=520,y2=600)]
    if kind=='none': people=None
    elif kind=='missing_key': del people[0]['y2']
    elif kind=='zero_width': people[0]['x2']=500
    elif kind=='reversed': people[0]['y2']=400
    elif kind=='negative': people[0]['x1']=-1
    elif kind=='bool': people[0]['x1']=True
    elif kind=='str': people[0]['x1']='500'
    elif kind=='nan': people[0]['x1']=float('nan')
    elif kind=='nonmapping': people=[[500,500,520,600]]
    baseline=missing()
    assert policy.update(2,baseline,[candidate(120)],[candidate(120)],people) is baseline


def test_observed_row_without_optional_bbox_can_anchor_when_two_scale_support_is_valid():
    policy=AnchoredCandidateRecovery(25)
    for n in range(2):
        baseline=observed(100+10*n); del baseline['bbox']
        assert policy.update(n,baseline,[candidate(100+10*n)],[candidate(100+10*n)],[]) is baseline
    assert policy.update(2,missing(),[candidate(120)],[candidate(120)],[])['state']=='observed'


def test_an_existing_observed_point_without_both_current_scales_breaks_anchor_consecutiveness():
    policy=AnchoredCandidateRecovery(25)
    policy.update(0,observed(100),[candidate(100)],[candidate(100)],[])
    current=observed(110)
    assert policy.update(1,current,[candidate(110)],[],[]) is current
    policy.update(2,observed(120),[candidate(120)],[candidate(120)],[])
    baseline=missing()
    assert policy.update(3,baseline,[candidate(130)],[candidate(130)],[]) is baseline


def test_current_candidate_streak_alone_can_never_bootstrap_baseline_anchor_history():
    policy=AnchoredCandidateRecovery(25)
    for n in range(20):
        baseline=missing()
        point=100+10*n
        assert policy.update(n,baseline,[candidate(point)],[candidate(point)],[]) is baseline

@pytest.mark.parametrize('which', ['primary','secondary','both'])
def test_incomplete_none_scale_preserves_unknown_without_borrowing_old_pools(which):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    a=None if which in ('primary','both') else [candidate(120)]
    b=None if which in ('secondary','both') else [candidate(120)]
    baseline=missing()
    assert policy.update(2,baseline,a,b,[]) is baseline


@pytest.mark.parametrize('flag,value', [('cut',1),('cut',None),('head_veto','true'),('head_veto',1)])
def test_invalid_flags_clear_history_before_a_valid_retry(flag,value):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    with pytest.raises((ValueError,TypeError)):
        policy.update(2,missing(),[candidate(120)],[candidate(120)],[],**{flag:value})
    baseline=missing()
    assert policy.update(2,baseline,[candidate(120)],[candidate(120)],[]) is baseline


def test_head_veto_on_an_observed_row_preserves_object_and_does_not_seed_new_anchor():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    baseline=observed(120,nested={'must_keep':[1]})
    assert policy.update(2,baseline,[candidate(120)],[candidate(120)],[],head_veto=True) is baseline
    unknown=missing()
    assert policy.update(3,unknown,[candidate(130)],[candidate(130)],[]) is unknown


def test_successful_and_failed_diagnostics_are_json_finite_and_report_actual_frame():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    result=policy.update(2,missing(),[candidate(120)],[candidate(120)],[])
    assert result['state']=='observed' and policy.last['applied'] is True
    assert policy.last['source_frame']==2
    json.dumps(policy.last,allow_nan=False)
    baseline=missing()
    assert policy.update(3,baseline,[],[],[]) is baseline
    assert policy.last['applied'] is False and policy.last['source_frame']==3
    json.dumps(policy.last,allow_nan=False)


def test_tiny_finite_fps_expires_history_without_nonfinite_diagnostics():
    policy=AnchoredCandidateRecovery(5e-324)
    seed(policy)
    baseline=missing()
    assert policy.update(2,baseline,[candidate(120)],[candidate(120)],[]) is baseline
    json.dumps(policy.last,allow_nan=False)
    assert policy.last['anchor_count']==0


def test_unrepresentable_source_integer_rejects_and_clears_previous_anchor_history():
    policy=AnchoredCandidateRecovery(25); seed(policy)
    with pytest.raises(ValueError):
        policy.update(10**1000,missing(),[],[],[])
    json.dumps(policy.last,allow_nan=False)
    baseline=missing()
    assert policy.update(2,baseline,[candidate(120)],[candidate(120)],[]) is baseline


def test_far_finite_pair_geometry_with_overflowing_cluster_distance_fails_closed_json_safely():
    policy=AnchoredCandidateRecovery(25)
    a=dict(bbox=[1.6e308,0,1.7e308,1e-307],confidence=.8)
    b=dict(bbox=[0,1.6e308,1e-307,1.7e308],confidence=.8)
    baseline=missing()
    assert policy.update(0,baseline,[a,b],deepcopy([a,b]),[]) is baseline
    json.dumps(policy.last,allow_nan=False)


@pytest.mark.parametrize('state', [float('nan'), {'invalid':'state'}, True])
def test_invalid_nonstring_state_is_not_exposed_as_nonfinite_audit_metadata(state):
    policy=AnchoredCandidateRecovery(25); seed(policy)
    baseline=missing(); baseline['state']=state
    assert policy.update(2,baseline,[candidate(120)],[candidate(120)],[]) is baseline
    json.dumps(policy.last,allow_nan=False)
