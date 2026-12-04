import copy

import cv2
import numpy as np
import pytest

from vision.person_pitch import filter_people,pitch_region


def field():
    image=np.full((200,400,3),100,np.uint8)
    image[80:]=(25,130,25)
    return image


def person(name,box):
    return dict(track_id=name,x1=box[0],y1=box[1],x2=box[2],y2=box[3],
                raw_team='team_b',team='team_b',source_frame=11,detection_confidence=.913)


def test_white_halfway_line_preserves_people_in_both_halves():
    image=field();image[:,198:207]=255
    rows=[person('left',(30,100,60,155)),person('right',(300,100,330,155))]
    kept,rejected,diagnostics=filter_people(image,rows)
    assert kept==rows and not rejected
    assert not diagnostics['bypass']
    assert diagnostics['component_count']==2
    hull=pitch_region(image)
    assert cv2.pointPolygonTest(hull,(320.,140.),False)>=0


def test_no_grass_bypasses_filter_without_fabricating_or_changing_rows():
    image=np.full((120,180,3),100,np.uint8)
    rows=[person('stand',(30,2,45,20)),person('low',(80,80,100,110))]
    kept,rejected,diagnostics=filter_people(image,rows)
    assert pitch_region(image) is None
    assert diagnostics['bypass'] and kept==rows and rejected==[]
    assert all(first is not second for first,second in zip(kept,rows))


def test_bottom_center_tolerance_retains_small_jump_but_rejects_distant_background():
    rows=[person('jump',(80,10,110,70)),person('stand',(80,5,110,35)),
          person('touchline',(120,45,145,75))]
    kept,rejected,diagnostics=filter_people(field(),rows)
    assert [row['track_id'] for row in kept]==['jump','touchline']
    assert [row['track_id'] for row in rejected]==['stand']
    assert diagnostics['rejected_rows']==1


def test_filter_preserves_geometry_ids_labels_order_and_input_image():
    image=field();original_image=image.copy()
    rows=[person('b',(210.25,100.5,230.125,180.75)),person('background',(40,2,70,35)),
          person('a',(20,100,55,190))]
    original_rows=copy.deepcopy(rows)
    kept,rejected,_=filter_people(image,rows)
    assert kept==[original_rows[0],original_rows[2]]
    assert rejected==[original_rows[1]]
    assert rows==original_rows and np.array_equal(image,original_image)
    assert all(row is not rows[index] for row,index in zip(kept,(0,2)))


def test_small_grass_patch_bypasses_unreliable_field_region():
    image=np.full((200,400,3),100,np.uint8);image[160:190,60:160]=(25,130,25)
    rows=[person('kept',(300,100,330,180))]
    kept,rejected,diagnostics=filter_people(image,rows)
    assert diagnostics['bypass'] and kept==rows and not rejected


@pytest.mark.parametrize('box',[(0,0,0,10),(10,0,0,10),(0,0,float('nan'),10)])
def test_invalid_geometry_is_rejected_even_when_grass_is_unavailable(box):
    with pytest.raises(ValueError,match='finite'):
        filter_people(np.zeros((20,20,3),np.uint8),[person('bad',box)])


def test_empty_rows_remain_empty():
    kept,rejected,diagnostics=filter_people(field(),[])
    assert kept==rejected==[]
    assert diagnostics['input_rows']==0


def test_full_hd_scaled_mask_keeps_both_pitch_halves_and_original_geometry():
    image=np.full((1080,1920,3),100,np.uint8)
    image[400:]=(25,130,25)
    # A line wider than the reduced closing kernel still separates grass;
    # substantial component union must retain players on both sides.
    image[:,948:993]=255
    rows=[person('left',(200.25,650.75,280.5,850.5)),
          person('background',(400,30,450,120)),
          person('right',(1580.125,700.5,1660.75,900.25))]
    original=copy.deepcopy(rows)
    kept,rejected,diagnostics=filter_people(image,rows)
    assert kept==[original[0],original[2]] and rejected==[original[1]]
    assert rows==original
    assert diagnostics['mask_width']==640 and diagnostics['mask_height']==360
    assert diagnostics['source_width']==1920 and diagnostics['source_height']==1080
    assert diagnostics['component_count']==2
    hull=pitch_region(image)
    assert cv2.pointPolygonTest(hull,(1620.,850.),False)>=0
    assert hull[:,:,0].max()>1900  # Hull coordinates have returned to source pixels.
