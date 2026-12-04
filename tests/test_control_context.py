import json
import pytest
from vision.control_context import conflict, digest, load_context
from vision.possession import Possession

OWNER=dict(track_id='a',team='team_a',x1=100,y1=100,x2=140,y2=200)
BALL=dict(x=130,y=200)


def detection(box,team='team_b',confidence=.8):
    return dict(bbox=box,team=team,confidence=confidence)


def test_measured_opponent_and_extra_unknown_person_veto_control():
    assert conflict(OWNER,BALL,[detection([130,110,170,205])])
    assert conflict(OWNER,BALL,[detection([145,180,185,220],'unknown')])
    assert not conflict(OWNER,BALL,[detection([500,100,540,200])])
    assert not conflict(OWNER,BALL,[detection([130,110,170,205],confidence=.3)])
    assert not conflict(OWNER,BALL,[detection([145,180,185,220],'unknown',float('nan'))])


def test_same_person_and_same_team_are_not_extra_contestants():
    assert not conflict(OWNER,BALL,[detection([100,100,140,200],'unknown')])
    assert not conflict(OWNER,BALL,[detection([130,110,170,205],'team_a')])
    assert not conflict(OWNER,BALL,[])


def test_context_cannot_assign_control_or_invent_a_ball():
    p=Possession(25)
    for _ in range(4):
        assert p.update(BALL,[dict(OWNER,control_context='contested')])[0]=='unknown'
        assert p.last['reason']=='context_contested'
    assert p.update(None,[OWNER])[0]=='unknown'
    assert p.last['reason']=='ball_missing'


def test_context_cache_requires_matching_tracks_window_and_unique_frames(tmp_path):
    players,ball,cache=tmp_path/'players.csv',tmp_path/'ball.csv',tmp_path/'context.json'
    players.write_text('players');ball.write_text('ball')
    meta=dict(source_sha256='source',source_start_frame=10,processed_frames=2)
    data=dict(meta,players_sha256=digest(players),ball_sha256=digest(ball),records=[dict(source_frame=10,conflicts={'a':{}})])
    assert load_context(cache,players,ball,meta)=={}
    cache.write_text(json.dumps(data));assert load_context(cache,players,ball,meta)=={10:{'a':{}}}
    ball.write_text('changed')
    with pytest.raises(ValueError,match='hashes'):load_context(cache,players,ball,meta)
    ball.write_text('ball')
    with pytest.raises(ValueError,match='source or window'):load_context(cache,players,ball,dict(meta,source_start_frame=11))
    cache.write_text(json.dumps(dict(data,records=data['records']*2)))
    with pytest.raises(ValueError,match='duplicate'):load_context(cache,players,ball,meta)
    cache.write_text(json.dumps(dict(data,records=[dict(source_frame=9,conflicts={})])))
    with pytest.raises(ValueError,match='Invalid'):load_context(cache,players,ball,meta)
