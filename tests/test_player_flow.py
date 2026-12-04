import copy
import cv2
import numpy as np
import pytest
from vision.player_flow import FlowPlayerTracker


def row(box, native='native', **extra):
    return dict(zip(('x1','y1','x2','y2'),box),track_id=native,raw_team='team_a',shirt_support=.8,**extra)


def blank():return np.zeros((160,240,3),dtype=np.uint8)


def test_measured_rows_geometry_order_and_count_are_preserved():
    original=[row([10,10,30,60],native='same'),row([100,20,125,70],native='same')]
    before=copy.deepcopy(original);f=FlowPlayerTracker(25)
    output=f.update(0,blank(),original)
    assert original==before and len(output)==len(original)
    assert output[0]['track_id']!=output[1]['track_id']
    for a,b in zip(output,original):
        assert {k:v for k,v in a.items() if k!='track_id'}=={k:v for k,v in b.items() if k!='track_id'}
    assert output[0] is not original[0]


def test_blank_image_uses_motion_for_search_and_preserves_identity():
    f=FlowPlayerTracker(25)
    first=f.update(0,blank(),[row([10,10,30,60])])[0]['track_id']
    assert f.update(1,blank(),[row([20,10,40,60],native='new-native')])[0]['track_id']==first
    assert f.update(2,blank(),[row([30,10,50,60])])[0]['track_id']==first
    assert f.update(3,blank(),[])==[]
    assert f.update(4,blank(),[row([50,10,70,60])])[0]['track_id']==first


def test_optical_flow_handles_translation_beyond_static_center_gate():
    # Structured texture translates35px; without flow, zero-IoU and center
    # distance/height=.7 fail association from the initially zero velocity.
    rng=np.random.default_rng(4);image=np.zeros((320,480,3),np.uint8)
    image[45:100,60:110]=rng.integers(0,256,(55,50,3),dtype=np.uint8)
    moved=cv2.warpAffine(image,np.float32([[1,0,35],[0,1,0]]),(480,320))
    f=FlowPlayerTracker(25)
    first=f.update(0,image,[row([60,45,90,95])])[0]['track_id']
    second=f.update(1,moved,[row([95,45,125,95])])[0]['track_id']
    assert second==first


def test_cuts_gaps_expiry_and_missing_rows_never_emit_predictions():
    f=FlowPlayerTracker(10,max_gap_seconds=.2)
    first=f.update(0,blank(),[row([10,10,30,60])])[0]['track_id']
    assert f.update(1,blank(),[])==[]
    assert f.update(2,blank(),[])==[]
    renewed=f.update(3,blank(),[row([10,10,30,60])])[0]['track_id']
    assert renewed!=first
    cut=f.update(4,blank(),[row([10,10,30,60])],cut=True)[0]['track_id']
    assert cut!=renewed
    gap=f.update(6,blank(),[row([10,10,30,60])])[0]['track_id']
    assert gap!=cut
    with pytest.raises(ValueError,match='increase'):f.update(6,blank(),[])


def test_strong_kit_conflict_blocks_matching_and_weak_evidence_does_not():
    f=FlowPlayerTracker(25)
    first=f.update(0,blank(),[row([10,10,30,60])])[0]['track_id']
    weak=row([10,10,30,60]);weak.update(raw_team='team_b',shirt_support=.5)
    assert f.update(1,blank(),[weak])[0]['track_id']==first
    f=FlowPlayerTracker(25)
    first=f.update(0,blank(),[row([10,10,30,60])])[0]['track_id']
    other=row([10,10,30,60]);other.update(raw_team='team_b',shirt_support=.8)
    assert f.update(1,blank(),[other])[0]['track_id']!=first


def test_nearby_detections_receive_unique_ids_deterministically():
    image=blank();rows=[row([10,10,40,60]),row([30,10,60,60])]
    ids=[]
    for _ in range(2):
        f=FlowPlayerTracker(25);f.update(0,image,rows)
        out=f.update(1,image,[row([11,10,41,60]),row([31,10,61,60])])
        ids.append([r['track_id'] for r in out]);assert len(set(ids[-1]))==2
    assert ids[0]==ids[1]


@pytest.mark.parametrize('fps,gap',[(0,.4),(-1,.4),(float('nan'),.4),(25,-1),(25,float('inf')),(True,.4)])
def test_invalid_constructor(fps,gap):
    with pytest.raises(ValueError):FlowPlayerTracker(fps,gap)


@pytest.mark.parametrize('box',[[10,10,10,50],[10,10,30,9],[float('nan'),0,20,50],[0,0,float('inf'),50]])
def test_invalid_geometry_does_not_advance_state(box):
    f=FlowPlayerTracker(25)
    with pytest.raises(ValueError):f.update(0,blank(),[row(box)])
    assert f.update(0,blank(),[row([10,10,30,60])])


def test_source_frame_and_image_validation():
    f=FlowPlayerTracker(25)
    with pytest.raises(ValueError,match='source frame'):f.update(0,blank(),[row([10,10,30,60],source_frame=1)])
    with pytest.raises(ValueError,match='uint8'):f.update(0,np.zeros((100,100),np.float32),[])
    with pytest.raises(ValueError):f.update(-1,blank(),[])
    assert f.update(0,blank(),[])==[]
