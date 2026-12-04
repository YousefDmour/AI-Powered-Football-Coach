from vision.ball_tracking import MultiDetectorAssociation
import pytest


def detection(x=100, confidence=.8):
    return dict(bbox=[x-5,95,x+5,105],confidence=confidence,near_person=False)


def test_recovery_history_advances_while_primary_is_selected():
    tracker=MultiDetectorAssociation()
    tracker.update([detection()], [], [detection(300)])
    assert tracker.update([detection(102)], [], [detection(302)])['origin']=='primary'
    found=tracker.update([], [], [detection(304)])
    assert found['origin']=='recovery' and found['x']==304
    missing=tracker.update([], [], [])
    assert missing['state']=='unknown' and missing['x'] is None


def test_reset_prevents_cross_scene_recovery_and_large_input_priority():
    tracker=MultiDetectorAssociation()
    tracker.update([], [detection()], [detection(300)])
    assert tracker.update([], [detection(102)], [detection(302)])['origin']=='large_input'
    tracker.reset()
    assert tracker.update([], [], [detection(304)])['state']=='unknown'


def test_weak_or_ambiguous_recovery_abstains():
    tracker=MultiDetectorAssociation()
    for _ in range(5):
        assert tracker.update([], [], [detection(confidence=.6)])['state']=='unknown'
    tracker.reset()
    for _ in range(5):
        assert tracker.update([], [], [detection(),detection(300)])['state']=='unknown'
    with pytest.raises(ValueError):MultiDetectorAssociation(1.1)

from vision.ball_tracking import CrossScaleAssociation


def test_cross_scale_accepts_isolated_agreement_but_not_stale_data():
    track=CrossScaleAssociation()
    assert track.update([detection(100,.6)],[detection(103,.65)])['origin']=='cross_scale'
    assert track.update([],[])['state']=='unknown'
    track.reset()
    assert track.update([detection(100,.6)],[detection(150,.65)])['state']=='unknown'


def test_cross_scale_rejects_near_person_and_ambiguous_single_frame():
    track=CrossScaleAssociation()
    near={**detection(),'near_person':True}
    assert track.update([near],[near])['state']=='unknown'
    track.reset()
    assert track.update([detection(),detection(300)],[detection()])['state']=='unknown'
