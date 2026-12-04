import pytest
from vision.ball_fusion import BallFusion


def observed(x=100,confidence=.3):
    return dict(state='observed',x=x,y=100,confidence=confidence)


def missing():return dict(state='unknown',x=None,y=None,confidence=None)


def test_recovery_needs_three_current_measurements_and_never_fills_a_gap():
    f=BallFusion()
    assert f.update(0,missing(),observed())['state']=='unknown'
    assert f.update(1,missing(),observed())['state']=='unknown'
    assert f.update(2,missing(),observed())['origin']=='expanded_recovery'
    assert f.update(3,missing(),missing())['x'] is None
    assert f.update(4,missing(),observed())['state']=='unknown'


def test_primary_is_preserved_and_disagreements_are_explicit():
    f=BallFusion()
    for n in range(3):r=f.update(n,observed(200),observed(100))
    assert r['x']==200 and r['origin']=='primary_model' and r['model_disagreement']
    assert f.update(3,missing(),observed(101))['origin']=='expanded_recovery'


def test_cuts_frame_gaps_jumps_and_low_confidence_reset_support():
    f=BallFusion()
    f.update(0,missing(),observed());f.update(1,missing(),observed())
    assert f.update(2,missing(),observed(),cut=True)['state']=='unknown'
    assert f.update(4,missing(),observed())['state']=='unknown'
    assert f.update(5,missing(),observed(500))['state']=='unknown'
    assert f.update(6,missing(),observed(500,.1))['state']=='unknown'
    assert f.update(7,missing(),observed(500,float('nan')))['state']=='unknown'
    assert f.update(8,missing(),observed(float('nan')))['state']=='unknown'
    with pytest.raises(ValueError):f.update(8,missing(),observed())


def test_invalid_primary_position_is_never_preserved_as_observed():
    f=BallFusion()
    for n in range(3):result=f.update(n,observed(float('nan')),observed(110))
    assert result['x']==110 and result['origin']=='expanded_recovery'
    assert f.update(3,observed(float('nan')),missing())['state']=='unknown'


@pytest.mark.parametrize('kwargs',[dict(confidence=float('nan')),dict(confirmations=1),dict(max_step=float('inf'))])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):BallFusion(**kwargs)


def test_deferred_recovery_matches_full_history_and_skips_long_primary_runs():
    from vision.ball_fusion import DemandBallFusion
    from collections import deque
    history=deque(maxlen=4)
    calls=[]
    def reset():history.clear()
    def measure(n,image,players):
        calls.append(n);history.append(n)
        return observed() if len(history)>=4 else missing()
    demand=DemandBallFusion(measure,reset)
    full=BallFusion();other=deque(maxlen=4)
    for n in range(60):
        primary=observed(102) if n<30 or n>=45 else missing()
        other.append(n);recovery=observed() if len(other)>=4 else missing()
        expected=full.update(n,primary,recovery)
        actual=demand.update(n,primary,None,[])
        assert (actual['state'],actual['x'])==(expected['state'],expected['x'])
    assert len(calls)<60
    assert calls[0]==25


def test_demand_reset_never_reuses_pre_cut_or_future_images():
    from vision.ball_fusion import DemandBallFusion
    seen=[]
    def measure(n,image,players):seen.append(n);return observed()
    f=DemandBallFusion(measure,lambda:None)
    for n in range(20):f.update(n,observed(),None,[])
    assert f.update(20,missing(),None,[],cut=True)['state']=='unknown'
    assert seen==[20]
    assert f.update(22,missing(),None,[])['state']=='unknown'
    assert seen==[20,22]


def test_demand_matches_actual_four_frame_association_over_cuts_and_bursts():
    from vision.ball_fusion import DemandBallFusion
    from vision.ball_tracking import CrossScaleAssociation
    import random
    rng=random.Random(42);deferred_track=CrossScaleAssociation();full_track=CrossScaleAssociation()
    def measure(n,payload,players):return deferred_track.update(*payload)
    demand=DemandBallFusion(measure,deferred_track.reset);full=BallFusion()
    recovery_count=0
    for n in range(500):
        cut=n in (150,300)
        if cut:full_track.reset()
        point=100+n%37
        cs=[]
        for scale in range(2):
            confidence=rng.choice((.15,.25,.6,.8))
            candidates=[] if rng.random()<.15 else [dict(bbox=[point-4,96,point+4,104],confidence=confidence,near_person=False)]
            cs.append(candidates)
        primary=observed(point) if (n//20)%3!=2 else missing()
        expected=full.update(n,primary,full_track.update(*cs),cut=cut)
        actual=demand.update(n,primary,cs,[],cut=cut)
        assert (actual['state'],actual['x'],actual['y'])==(expected['state'],expected['x'],expected['y'])
        recovery_count+=actual['origin']=='expanded_recovery'
    assert recovery_count>0 and demand.measured_frames<500
