import pytest
from vision.possession import Possession
from vision.team_colors import StableTeamSmoother


def player(track='1', team='team_a', left=90, **extras):
    return dict(track_id=track, team=team, x1=left, y1=0, x2=left+20, y2=100, **extras)


def test_control_is_causal_and_missing_measurements_reset_confirmation():
    p=Possession(10);ball=dict(x=100,y=100)
    assert p.update(ball,[player()])[0]=='unknown'
    assert p.last['reason']=='confirming' and p.last['track_id'] is None
    assert p.update(ball,[player()])[0]=='unknown'
    assert p.update(ball,[player()])[0]=='team_a'
    assert p.last['track_id']=='1'
    assert p.update(None,[player()])[0]=='unknown'
    assert p.last['reason']=='ball_missing'
    assert p.update(ball,[player()])[0]=='unknown'
    assert p.counts['team_a']==1


def test_hysteresis_requires_confirmed_same_player_and_never_survives_cut():
    p=Possession(10)
    for _ in range(3):p.update(dict(x=100,y=100),[player()])
    assert p.update(dict(x=100,y=130),[player()])[0]=='team_a'
    assert p.update(dict(x=100,y=130),[player('2')])[0]=='unknown'
    for _ in range(3):p.update(dict(x=100,y=100),[player()])
    assert p.update(dict(x=100,y=130),[player()],cut=True)[0]=='unknown'


def test_mixed_shirts_and_rivals_beyond_acquisition_radius_are_not_control():
    ball=dict(x=100,y=100)
    assert Possession.assess(ball,[player(blue=.2,white=.6)])['reason']=='mixed_shirts'
    assert Possession.assess(dict(x=100,y=122),[player(),player('2','team_b',left=120)])['reason']=='contested'
    assert Possession.assess(ball,[player(raw_team='team_b')])['reason']=='team_conflict'
    assert Possession.assess(ball,[player(team='unknown')])['reason']=='player_team_unknown'
    assert Possession.assess(dict(x=float('nan'),y=100),[player()])['reason']=='ball_invalid'


def test_team_hold_expires_and_cannot_cross_identity_conflict_or_gap():
    s=StableTeamSmoother(10)
    assert s.update('a','team_a',0)=='unknown'
    assert s.update('a','team_a',1)=='team_a'
    assert s.update('a','unknown',2)=='team_a'
    assert s.update('a','unknown',4)=='team_a'
    assert s.update('a','unknown',5)=='unknown'
    assert s.update('b','unknown',5)=='unknown'
    s.reset()
    s.update('a','team_a',0);s.update('a','team_a',1)
    assert s.update('a','team_b',2)=='unknown'
    assert s.update('a','unknown',3)=='unknown'
    assert s.update('a','unknown',10)=='unknown'
    with pytest.raises(ValueError):s.update('a','team_a',10)


@pytest.mark.parametrize('fps',[0,-1,float('nan'),float('inf')])
def test_invalid_fps(fps):
    with pytest.raises(ValueError):Possession(fps)


def test_short_missing_gap_uses_past_evidence_but_never_creates_missing_control():
    p=Possession(25); ball=dict(x=100,y=100)
    assert p.update(ball,[player()])[0]=='unknown'
    assert p.update(ball,[player()])[0]=='unknown'
    assert p.update(None,[player()])[0]=='unknown'
    assert p.update(ball,[player()])[0]=='team_a'
    assert p.counts['team_a']==1 and p.counts['unknown']==3
    for _ in range(p.window):p.update(None,[player()])
    assert p.update(ball,[player()])[0]=='unknown'


def test_future_frames_do_not_rewrite_saved_control_results():
    p=Possession(25);frames=[]
    for _ in range(5):
        p.update(dict(x=100,y=100),[player()]);frames.append(p.last.copy())
    assert [r['team'] for r in frames]==['unknown','unknown','team_a','team_a','team_a']
    assert frames[0]['track_id'] is None
