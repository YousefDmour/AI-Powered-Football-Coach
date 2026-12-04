"""Experimental recovery must earn every emitted current measurement."""
import copy

import cv2
import numpy as np
import pytest

from experiments.integrated import guarded_airborne_017 as recovery


def proposal(box=(25,25,35,35),confidence=.7):
    return dict(bbox=list(box),confidence=confidence)


def image():
    return np.full((120,180,3),255,np.uint8)


def reliable(*args):
    return dict(reliable=True,residual_source=10.,threshold_source=3.)


@pytest.fixture
def tracker(monkeypatch):
    hull=np.array([[[0,0]],[[179,0]],[[179,119]],[[0,119]]],np.int32)
    monkeypatch.setattr(recovery,'pitch_region',lambda frame:hull)
    instance=recovery.GuardedAirborneRecovery()
    monkeypatch.setattr(instance,'_motion',reliable)
    return instance


def feed(instance,first=None,second=None,start=0,count=3,people=()):
    first=[proposal()] if first is None else first
    second=[proposal(confidence=.6)] if second is None else second
    return [instance.update(n,image(),first,second,people) for n in range(start,start+count)]


def test_current_measured_bbox_is_preserved_without_mutating_detector_inputs(tracker):
    first=[proposal((25,25,35,35),.8)];second=[proposal((26,25,36,35),.6)]
    saved=copy.deepcopy((first,second));rows=feed(tracker,first,second)
    assert [row['state'] for row in rows]==['unknown','unknown','observed']
    assert rows[-1]['bbox']==first[0]['bbox']
    assert (rows[-1]['x'],rows[-1]['y'])==(30.,30.)
    assert rows[-1]['confidence']==.8
    assert (first,second)==saved
    assert tracker.last['motion_transitions']==2


@pytest.mark.parametrize('box',[
    (25,25,27,35),(25,25,56,35),(25,25,35,27),(25,25,35,56),
    (25,25,30,35),(25,25,35,30),(0,25,10,35),(170,25,180,35),
    (25,25,float('nan'),35),(25,25,25,35),
])
def test_invalid_size_aspect_edge_and_geometry_cannot_confirm(tracker,box):
    assert all(row['state']=='unknown' for row in feed(tracker,[proposal(box)],[proposal(box,.6)]))


@pytest.mark.parametrize('first,second',[(.34,.9),(.9,.34),(.54,.54),(float('nan'),.9),(1.01,.8)])
def test_both_models_need_confidence_and_one_needs_strong_support(tracker,first,second):
    rows=feed(tracker,[proposal(confidence=first)],[proposal(confidence=second)])
    assert all(row['state']=='unknown' for row in rows)


def test_confidence_threshold_boundaries_are_inclusive(tracker):
    assert feed(tracker,[proposal(confidence=.35)],[proposal(confidence=.55)])[-1]['state']=='observed'


@pytest.mark.parametrize('second',[(30,25,40,35),(34,20,64,50)])
def test_center_nearness_does_not_replace_box_iou_and_center_limit(tracker,second):
    first=(25,25,35,35) if second[0]==30 else (25,20,55,50)
    assert all(row['state']=='unknown' for row in feed(tracker,[proposal(first)],[proposal(second,.6)]))


def test_competing_agreed_objects_are_ambiguous_and_duplicate_scales_are_not(tracker):
    first=[proposal(confidence=.8),proposal((95,25,105,35),.75)]
    second=[proposal(confidence=.7),proposal((95,25,105,35),.65)]
    assert feed(tracker,first,second)[-1]['state']=='unknown'
    assert tracker.last['reason']=='ambiguous_pairs'
    assert feed(tracker,[proposal(),proposal(confidence=.65)],start=3)[-1]['state']=='observed'


def test_measured_people_veto_even_with_five_pixel_clearance_margin(tracker):
    rows=feed(tracker,people=[(35,20,45,40)])
    assert all(row['state']=='unknown' for row in rows)
    assert tracker.last['reason']=='person_overlap'
    assert feed(tracker,start=3,people=[(37,20,47,40)])[-1]['state']=='observed'


def test_unreliable_pitch_and_far_outside_candidates_fail_closed(tracker,monkeypatch):
    monkeypatch.setattr(recovery,'pitch_region',lambda frame:None)
    assert feed(tracker)[-1]['state']=='unknown'
    assert tracker.last['reason']=='pitch_unavailable'
    hull=np.array([[[0,60]],[[179,60]],[[179,119]],[[0,119]]],np.int32)
    monkeypatch.setattr(recovery,'pitch_region',lambda frame:hull)
    assert feed(tracker,start=3)[-1]['state']=='unknown'
    assert tracker.last['reason']=='outside_pitch_neighborhood'
    assert feed(tracker,[proposal((25,45,35,55))],[proposal((25,45,35,55),.6)],start=6)[-1]['state']=='observed'


def test_missing_measurement_cuts_and_nonconsecutive_frames_reset_confirmation(tracker):
    assert feed(tracker,count=2)[-1]['state']=='unknown'
    assert tracker.update(2,image(),[],[])['state']=='unknown'
    assert feed(tracker,start=3)[-1]['state']=='observed'
    assert tracker.update(6,image(),[proposal()],[proposal(confidence=.6)],cut=True)['state']=='unknown'
    assert feed(tracker,start=7,count=2)[-1]['state']=='observed'
    assert tracker.update(10,image(),[proposal()],[proposal(confidence=.6)])['state']=='unknown'
    assert tracker.last['reset']


def test_large_step_cannot_bridge_a_new_object(tracker):
    feed(tracker,count=2)
    far=proposal((130,25,140,35));result=tracker.update(2,image(),[far],[dict(far,confidence=.6)])
    assert result['state']=='unknown' and tracker.last['streak']==1


def test_motion_requires_reliability_and_two_residual_transitions(tracker,monkeypatch):
    monkeypatch.setattr(tracker,'_motion',lambda *args:dict(reliable=False,reason='too_few_features'))
    assert feed(tracker)[-1]['state']=='unknown' and tracker.last['reason']=='motion_unreliable'
    monkeypatch.setattr(tracker,'_motion',lambda *args:dict(reliable=True,residual_source=2.,threshold_source=3.))
    assert feed(tracker,start=3)[-1]['state']=='unknown' and tracker.last['reason']=='background_rigid'
    monkeypatch.setattr(tracker,'_motion',reliable)
    assert tracker.update(6,image(),[proposal()],[proposal(confidence=.6)])['state']=='unknown'
    assert tracker.update(7,image(),[proposal()],[proposal(confidence=.6)])['state']=='observed'


def test_actual_white_appearance_and_weak_optical_flow_fail_closed(monkeypatch):
    tracker=recovery.GuardedAirborneRecovery()
    black=np.zeros((120,180,3),np.uint8)
    assert tracker.update(0,black,[proposal()],[proposal(confidence=.6)])['state']=='unknown'
    assert tracker.last['reason']=='no_valid_pair'
    motion=recovery.estimate_camera_residual(image(),image(),(30,30),(40,30),candidate_box=(25,25,35,35))
    assert not motion['reliable'] and motion['reason']=='too_few_features'


def _textured_source():
    rng=np.random.default_rng(81)
    gray=rng.integers(30,130,(300,640),dtype=np.uint8)
    frame=np.repeat(gray[:,:,None],3,axis=2)
    frame[100:,:,0]=rng.integers(20,70,(200,640),dtype=np.uint8)
    frame[100:,:,1]=rng.integers(130,210,(200,640),dtype=np.uint8)
    frame[100:,:,2]=rng.integers(20,70,(200,640),dtype=np.uint8)
    return frame


def _synthetic_frame(base,n,extra_motion):
    frame=cv2.warpAffine(base,np.float32([[1,0,n*3],[0,1,0]]),(640,300),borderMode=cv2.BORDER_REFLECT)
    x=150+n*(3+extra_motion);y=75
    cv2.circle(frame,(x,y),4,(255,255,255),-1)
    return frame,proposal((x-4,y-4,x+4,y+4),.8)


def test_real_lk_rejects_camera_rigid_distractor_and_accepts_independent_motion():
    # A textured pitch and dark advertising strip move3px/frame. The candidate
    # is25px outside the pitch; it is either camera-rigid or moves11px extra.
    base=_textured_source()
    stationary=recovery.GuardedAirborneRecovery();moving=recovery.GuardedAirborneRecovery()
    for n in range(3):
        a,pa=_synthetic_frame(base,n,0);b,pb=_synthetic_frame(base,n,11)
        rejected=stationary.update(n,a,[pa],[dict(pa,confidence=.6)])
        accepted=moving.update(n,b,[pb],[dict(pb,confidence=.6)])
        assert rejected['state']=='unknown'
    assert stationary.last['reason']=='background_rigid'
    assert stationary.last['motion']['reliable']
    assert accepted['state']=='observed'
    assert moving.last['motion']['inlier_ratio']>=.7
    assert moving.last['motion']['residual_source']>=moving.last['motion']['threshold_source']
    assert accepted['bbox']==pb['bbox']


def test_invalid_frames_and_images_do_not_advance_state(tracker):
    with pytest.raises(ValueError):tracker.update(0,np.zeros((10,10,3),np.float32),[],[])
    tracker.update(0,image(),[proposal()],[proposal(confidence=.6)])
    with pytest.raises(ValueError,match='increase'):tracker.update(0,image(),[],[])
    with pytest.raises(ValueError):tracker.update(-1,image(),[],[])


def test_affine_residual_is_reported_in_source_pixels_after_mask_downscaling():
    base=_textured_source()
    tracker=recovery.GuardedAirborneRecovery()
    for n in range(3):
        small,candidate=_synthetic_frame(base,n,11)
        large=cv2.resize(small,(1280,600),interpolation=cv2.INTER_NEAREST)
        candidate=dict(candidate,bbox=[2*v for v in candidate['bbox']])
        result=tracker.update(n,large,[candidate],[dict(candidate,confidence=.6)])
    assert result['state']=='observed'
    assert 20 < tracker.last['motion']['residual_source'] < 24
    assert result['bbox']==candidate['bbox']
