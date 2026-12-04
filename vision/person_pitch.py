"""Current-frame pitch neighborhood for filtering measured person boxes.

A conservative color/geometry heuristic, not player or referee recognition. It
never creates boxes, changes IDs, reads future frames or changes kit labels.
"""
from collections.abc import Mapping
import math

import cv2
import numpy as np


POLICY = dict(hsv_lower=(35,45,35), hsv_upper=(90,255,255),
    mask_work_max_width=640,
    closing_ellipse_image_height_fraction=.01,
    minimum_substantial_component_frame_fraction=.01,
    minimum_total_raw_grass_frame_fraction=.15,
    maximum_outside_bottom_center_height_fraction=.25)


def _region(frame):
    if (not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8
            or frame.ndim!=3 or frame.shape[2]!=3 or min(frame.shape[:2])<1):
        raise ValueError('Pitch filtering requires a nonempty uint8 BGR image')
    height,width=frame.shape[:2]
    # Preserve source-pixel color evidence. Only binary morphology/components
    # use the smaller work image; measured boxes always stay in source pixels.
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    grass=cv2.inRange(hsv,np.array(POLICY['hsv_lower'],np.uint8),
                      np.array(POLICY['hsv_upper'],np.uint8))
    raw_fraction=cv2.countNonZero(grass)/grass.size
    work_width=min(width,POLICY['mask_work_max_width'])
    work_height=max(1,round(height*work_width/width))
    small=cv2.resize(grass,(work_width,work_height),interpolation=cv2.INTER_NEAREST)
    diameter=max(3,round(work_height*POLICY['closing_ellipse_image_height_fraction']))
    if diameter%2==0:diameter+=1
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(diameter,diameter))
    closed=cv2.morphologyEx(small,cv2.MORPH_CLOSE,kernel)
    count,labels,stats,_=cv2.connectedComponentsWithStats(closed,connectivity=8)
    substantial=[i for i in range(1,count)
                 if stats[i,cv2.CC_STAT_AREA]>=small.size*POLICY['minimum_substantial_component_frame_fraction']]
    retained=np.uint8(np.isin(labels,substantial))*255
    bypass=raw_fraction<POLICY['minimum_total_raw_grass_frame_fraction'] or not substantial
    diagnostics=dict(bypass=bypass,raw_green_fraction=raw_fraction,
        component_count=len(substantial),closing_kernel_diameter=diameter,
        retained_green_fraction=cv2.countNonZero(retained)/retained.size,
        mask_width=work_width,mask_height=work_height,source_width=width,source_height=height)
    if bypass:return None,diagnostics
    contours,_=cv2.findContours(retained,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    hull=cv2.convexHull(np.concatenate(contours)).astype(np.float32)
    # Actual shape ratios handle rounding in non-16:9 sources. This maps the
    # reduced-mask hull back without rescaling or changing any detection box.
    hull[:,:,0]*=width/work_width
    hull[:,:,1]*=height/work_height
    return hull,diagnostics


def pitch_region(frame):
    """Return a convex OpenCV contour of substantial grass, or None to bypass.

    Closing bridges small white-line gaps; joining substantial components also
    preserves both pitch halves when a long painted line separates them. Frames
    with less than15% raw green coverage retain every valid measured box.
    Binary mask work is capped at640px width and the hull maps back to the
    original image coordinates before any measured person is checked.
    """
    return _region(frame)[0]


def _bbox(row):
    try:box=tuple(float(row[key]) for key in ('x1','y1','x2','y2'))
    except (KeyError,TypeError,ValueError,OverflowError) as error:
        raise ValueError('Person rows require finite x1,y1,x2,y2 coordinates') from error
    if not all(math.isfinite(value) for value in box) or box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError('Person boxes must be finite with positive width and height')
    return box


def filter_people(frame,rows):
    """Return copied kept/rejected rows and frame diagnostics.

    The bottom center may lie outside the hull by up to one quarter of the box
    height, allowing feet near white boundaries or a player in a small jump.
    Every measured field is preserved, including coordinates, order, IDs, source
    timestamps and existing raw/smoothed team labels. Input rows are not mutated.
    """
    if hasattr(rows,'to_dict'):rows=rows.to_dict('records')
    try:rows=list(rows)
    except TypeError as error:raise ValueError('Person rows must be dictionary rows') from error
    if any(not isinstance(row,Mapping) for row in rows):
        raise ValueError('Person rows must be dictionary rows')
    hull,diagnostics=_region(frame)
    kept,rejected=[],[]
    for row in rows:
        x1,y1,x2,y2=_bbox(row)
        retain=True
        if hull is not None:
            distance=cv2.pointPolygonTest(hull,((x1+x2)/2,y2),True)
            retain=distance>=-(y2-y1)*POLICY['maximum_outside_bottom_center_height_fraction']
        (kept if retain else rejected).append(dict(row))
    diagnostics.update(input_rows=len(rows),kept_rows=len(kept),rejected_rows=len(rejected))
    return kept,rejected,diagnostics
