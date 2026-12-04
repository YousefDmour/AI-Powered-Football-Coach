import numpy as np
import pytest
from vision.airborne_recovery import OffPitchRecovery,small_white_ball


def candidate(x=100,confidence=.4):return dict(bbox=[x-4,96,x+4,104],confidence=confidence)


def test_current_cross_scale_temporal_agreement_is_required():
    t=OffPitchRecovery()
    for n in range(2):assert t.update([candidate()],[candidate(101,.2)],frame=n)['state']=='unknown'
    r=t.update([candidate()],[candidate(101,.2)],frame=2)
    assert r['x']==100 and r['origin']=='off_pitch_agreement'
    assert t.update([],[],frame=3)['x'] is None
    assert t.update([candidate()],[candidate()],frame=4)['state']=='unknown'


def test_one_scale_low_confidence_ambiguity_and_motion_reset():
    t=OffPitchRecovery()
    assert t.update([candidate()],[])['state']=='unknown'
    assert t.update([candidate(.4)], [candidate(.4,.19)])['state']=='unknown'
    assert t.update([candidate(),candidate(200)],[candidate(),candidate(200)])['state']=='unknown'
    t.update([candidate()],[candidate()]);t.update([candidate()],[candidate()])
    assert t.update([candidate(500)],[candidate(500)])['state']=='unknown'


def test_cuts_gaps_and_nonfinite_candidates_cannot_confirm():
    t=OffPitchRecovery()
    t.update([candidate()],[candidate()],frame=0);t.update([candidate()],[candidate()],frame=1)
    assert t.update([candidate()],[candidate()],frame=2,cut=True)['state']=='unknown'
    assert t.update([candidate()],[candidate()],frame=4)['state']=='unknown'
    assert t.update([candidate(confidence=float('nan'))],[candidate()],frame=5)['state']=='unknown'
    with pytest.raises(ValueError):t.update([],[],frame=5)


def test_horizontal_edge_rejected_but_top_edge_can_be_measured():
    im=np.full((100,200,3),220,dtype=np.uint8)
    assert small_white_ball(im,[95,0,105,10])
    assert not small_white_ball(im,[190,40,200,50])
    assert not small_white_ball(im,[95,0,float('nan'),10])
