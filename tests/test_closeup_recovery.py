import numpy as np
from vision.ball_tracking import valid_closeup_ball, recover_closeup


def detection(x=100, confidence=.8):
    return dict(bbox=[x,100,x+60,160], confidence=confidence)


def test_large_white_ball_can_be_detected_without_grass():
    frame = np.zeros((720,1280,3), dtype=np.uint8)
    frame[100:160,100:160] = 220
    assert valid_closeup_ball(frame, detection()['bbox'], .8)
    assert not valid_closeup_ball(frame, detection()['bbox'], .54)
    assert not valid_closeup_ball(frame, [100,100,500,500], .9)
    assert not valid_closeup_ball(frame, [100,100,120,120], .9)
    assert not valid_closeup_ball(frame, [100,100,float('nan'),160], .9)
    assert not valid_closeup_ball(frame, [-1,100,60,160], .9)
    assert not valid_closeup_ball(np.zeros_like(frame), detection()['bbox'], .9)


def test_recovery_requires_current_frame_agreement_and_unambiguous_measurements():
    result = recover_closeup([detection()], [detection(102,.9)])
    assert result['x'] == 132 and result['origin'] == 'closeup_cross_scale'
    assert recover_closeup([detection()], []) is None
    assert recover_closeup([], [detection()]) is None
    assert recover_closeup([detection()], [detection(300)]) is None
    assert recover_closeup([detection(confidence=.6)], [detection(confidence=.65)]) is None
    assert recover_closeup([detection(), detection(300,.79)], [detection()]) is None
    assert recover_closeup([detection()], [detection(), detection(300,.79)]) is None
