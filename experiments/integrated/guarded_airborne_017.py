"""Experimental measured airborne recovery; never enabled by production imports.

Inputs are proposals from two checkpoint models, prefiltered by the harvester to
fail the normal green-context rule. Agreement is correlated evidence, not proof.
Only current measured boxes are emitted; affine motion is an acceptance gate.
"""
from collections.abc import Mapping
import math
from numbers import Integral

import cv2
import numpy as np

from vision.airborne_recovery import small_white_ball
from vision.ball_quality import horizontal_box_visible
from vision.person_pitch import pitch_region


POLICY = dict(minimum_box_side=3, maximum_box_side=30, aspect_range=[.6, 1.67],
    minimum_model_confidence=.35, minimum_stronger_confidence=.55,
    minimum_pair_iou=.4, maximum_pair_center_distance=8,
    competing_confidence_margin=.1, competing_center_distance=20,
    person_margin_source_pixels=5, pitch_outside_height_fraction=.12,
    confirmation_frames=3, maximum_source_step=85,
    motion_work_max_width=640, minimum_flow_points=20,
    maximum_flow_forward_backward_error=1.5, maximum_flow_error=30,
    affine_ransac_threshold=2, minimum_affine_inlier_ratio=.7,
    minimum_source_motion_residual=3, inlier_error_multiplier=3,
    candidate_exclusion_padding_source_pixels=14,
    input_scope='harvester_prefiltered_non_green_context')


def _unknown():
    return dict(state='unknown', x=None, y=None, confidence=None, bbox=None,
                origin=None)


def _point(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def _iou(a, b):
    intersection = max(0., min(a[2],b[2])-max(a[0],b[0])) * max(0., min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection/union if union > 0 else 0.


def _box(value):
    if isinstance(value, Mapping):
        value = [value.get(key) for key in ('x1','y1','x2','y2')]
    try:
        if isinstance(value, (str,bytes)) or len(value) != 4:
            raise ValueError('Four box coordinates required')
        values = tuple(float(v) for v in value)
    except (ValueError,TypeError,OverflowError) as error:
        raise ValueError('Finite positive boxes required') from error
    if not all(math.isfinite(v) for v in values) or values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError('Finite positive boxes required')
    return values


def _candidate(row, image):
    try:
        box = _box(row['bbox'])
        if isinstance(row['confidence'], bool):
            return None
        confidence = float(row['confidence'])
    except (ValueError,TypeError,KeyError,OverflowError):
        return None
    width,height = box[2]-box[0],box[3]-box[1]
    if (not math.isfinite(confidence) or not .35 <= confidence <= 1
            or not (3 <= width <= 30 and 3 <= height <= 30)
            or not .6 <= width/height <= 1.67
            or not horizontal_box_visible(image.shape[1], box)
            or not small_white_ball(image, box)):
        return None
    return dict(bbox=box, confidence=confidence)


def _gray_work(image):
    height,width = image.shape[:2]
    work_width = min(width,640)
    work_height = max(2,round(height*work_width/width))
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    if (work_width,work_height) != (width,height):
        gray = cv2.resize(gray,(work_width,work_height),interpolation=cv2.INTER_AREA)
    return gray, np.asarray([work_width/width,work_height/height],np.float64)


def estimate_camera_residual(previous_image, image, previous_point, point,
                             people=(), candidate_box=None):
    """Measure candidate motion against affine background, or fail closed.

    LK/error/RANSAC gates use the <=640px working image. Residual and inlier
    reprojection errors are converted back to actual source pixel coordinates.
    Previous measured people and the candidate patch cannot supply features.
    """
    result = dict(reliable=False,reason='flow_unavailable',feature_count=0,
                  consistent_points=0,inlier_ratio=None,inlier_error_source=None,
                  residual_source=None,threshold_source=None,affine_work=None)
    if previous_image.shape != image.shape:
        result['reason']='image_shape_changed'
        return result
    before,scale = _gray_work(previous_image)
    current,_ = _gray_work(image)
    mask=np.full(before.shape,255,np.uint8)
    exclusions=list(people)
    if candidate_box is not None:
        box=_box(candidate_box);padding=14
        exclusions.append((box[0]-padding,box[1]-padding,box[2]+padding,box[3]+padding))
    for value in exclusions:
        left,top,right,bottom=_box(value)
        x1=max(0,math.floor(left*scale[0]));x2=min(mask.shape[1],math.ceil(right*scale[0]))
        y1=max(0,math.floor(top*scale[1]));y2=min(mask.shape[0],math.ceil(bottom*scale[1]))
        if x2>x1 and y2>y1:mask[y1:y2,x1:x2]=0
    try:
        features=cv2.goodFeaturesToTrack(before,maxCorners=200,qualityLevel=.01,
                                        minDistance=5,blockSize=3,mask=mask)
        if features is None:
            result['reason']='too_few_features'
            return result
        result['feature_count']=len(features)
        if len(features)<20:
            result['reason']='too_few_features'
            return result
        tracked,status,error=cv2.calcOpticalFlowPyrLK(before,current,features,None,
                                                    winSize=(21,21),maxLevel=3)
        if tracked is None or status is None or error is None:
            return result
        start=features.reshape(-1,2);end=tracked.reshape(-1,2)
        valid=((status.ravel()==1)&np.isfinite(end).all(axis=1)
               &np.isfinite(error.ravel())&(error.ravel()<=30)
               &(end[:,0]>=0)&(end[:,0]<current.shape[1])
               &(end[:,1]>=0)&(end[:,1]<current.shape[0]))
        start,end=start[valid],end[valid]
        if len(start)<20:
            result['reason']='too_few_consistent_points'
            result['consistent_points']=len(start)
            return result
        back,back_status,_=cv2.calcOpticalFlowPyrLK(current,before,
            np.ascontiguousarray(end.reshape(-1,1,2)),None,winSize=(21,21),maxLevel=3)
        if back is None or back_status is None:return result
        returned=back.reshape(-1,2)
        keep=((back_status.ravel()==1)&np.isfinite(returned).all(axis=1)
              &(np.linalg.norm(returned-start,axis=1)<=1.5))
        start,end=start[keep],end[keep]
        result['consistent_points']=len(start)
        if len(start)<20:
            result['reason']='too_few_consistent_points'
            return result
        affine,inliers=cv2.estimateAffinePartial2D(start,end,method=cv2.RANSAC,
            ransacReprojThreshold=2,maxIters=1000,confidence=.99,refineIters=10)
    except cv2.error:
        return result
    if affine is None or inliers is None or not np.isfinite(affine).all():
        result['reason']='affine_unavailable'
        return result
    inside=inliers.ravel().astype(bool)
    ratio=float(inside.mean());result['inlier_ratio']=ratio
    if ratio<.7:
        result['reason']='insufficient_affine_inliers'
        return result
    projected=start @ affine[:,:2].T + affine[:,2]
    errors=np.linalg.norm((projected[inside]-end[inside])/scale,axis=1)
    median_error=float(np.median(errors))
    old=np.asarray(previous_point,np.float64)*scale
    expected=affine[:,:2] @ old + affine[:,2]
    residual=float(np.linalg.norm((np.asarray(point)*scale-expected)/scale))
    threshold=max(3.,3*median_error)
    result.update(reliable=True,reason='measured',inlier_error_source=median_error,
                  residual_source=residual,threshold_source=threshold,
                  affine_work=affine.tolist())
    return result


class GuardedAirborneRecovery:
    """Frozen research gate for two current measured checkpoint proposals."""
    def __init__(self):
        self.last_frame=None
        self._clear()
        self.last={}

    def _clear(self):
        self.previous=None
        self.previous_box=None
        self.previous_image=None
        self.previous_people=()
        self.streak=0
        self.motion_transitions=0

    def reset(self):
        self.last_frame=None
        self._clear()
        self.last={}

    def _motion(self, image, point):
        return estimate_camera_residual(self.previous_image,image,self.previous,
            point,self.previous_people,self.previous_box)

    def update(self,frame_number,image,first,second,people=(),cut=False):
        if isinstance(frame_number,bool) or not isinstance(frame_number,Integral) or frame_number<0:
            raise ValueError('Frame numbers must be nonnegative integers')
        frame_number=int(frame_number)
        if self.last_frame is not None and frame_number<=self.last_frame:
            raise ValueError('Recovery frames must strictly increase')
        if not isinstance(cut,bool):raise ValueError('cut must be boolean')
        if (not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3
                or image.shape[2]!=3 or min(image.shape[:2])<2):
            raise ValueError('Recovery requires a nonempty uint8 BGR image')
        measured_people=tuple(_box(row) for row in people)
        first,second=list(first),list(second)
        discontinuity=self.last_frame is not None and frame_number!=self.last_frame+1
        changed_shape=self.previous_image is not None and image.shape!=self.previous_image.shape
        if cut or discontinuity or changed_shape:self._clear()
        self.last_frame=frame_number
        info=dict(frame=frame_number,input_scope=POLICY['input_scope'],
                  input_candidates=[len(first),len(second)],valid_candidates=[0,0],
                  pair_count=0,streak=0,motion_transitions=0,
                  reset=bool(cut or discontinuity or changed_shape),reason='no_valid_pair')
        candidates=[]
        for index,stream in enumerate((first,second)):
            valid=[candidate for row in stream if (candidate:=_candidate(row,image)) is not None]
            candidates.append(valid);info['valid_candidates'][index]=len(valid)
        pairs=[]
        for a in candidates[0]:
            for b in candidates[1]:
                if (max(a['confidence'],b['confidence'])>=.55
                        and math.dist(_point(a['bbox']),_point(b['bbox']))<=8
                        and _iou(a['bbox'],b['bbox'])>=.4):
                    chosen=a if a['confidence']>=b['confidence'] else b
                    # Rank by weaker-model support; preserve the stronger actual
                    # measured bbox/confidence when emitting, never average boxes.
                    pairs.append((min(a['confidence'],b['confidence']),chosen,a,b))
        info['pair_count']=len(pairs)
        if not pairs:
            self._clear();self.last=info;return _unknown()
        hull=pitch_region(image)
        if hull is None:
            self._clear();info['reason']='pitch_unavailable';self.last=info;return _unknown()
        eligible=[];person_veto=outside_veto=0
        for pair in pairs:
            points=[_point(pair[2]['bbox']),_point(pair[3]['bbox'])]
            if any(left-5<=x<=right+5 and top-5<=y<=bottom+5
                   for x,y in points for left,top,right,bottom in measured_people):
                person_veto+=1;continue
            if any(cv2.pointPolygonTest(hull,point,True)<-.12*image.shape[0] for point in points):
                outside_veto+=1;continue
            eligible.append(pair)
        info.update(person_veto_pairs=person_veto,outside_pitch_veto_pairs=outside_veto,
                    eligible_pair_count=len(eligible))
        if not eligible:
            self._clear();info['reason']='person_overlap' if person_veto else 'outside_pitch_neighborhood'
            self.last=info;return _unknown()
        eligible.sort(key=lambda pair:(-pair[0],-pair[1]['confidence'],*pair[1]['bbox']))
        score,best,a,b=eligible[0];point=_point(best['bbox'])
        if any(other[0]>=score-.1 and math.dist(_point(other[1]['bbox']),point)>20 for other in eligible[1:]):
            self._clear();info['reason']='ambiguous_pairs';self.last=info;return _unknown()
        info.update(point=list(point),bbox=list(best['bbox']),pair_confidence=score,
                    model_confidences=[a['confidence'],b['confidence']])
        step=math.dist(self.previous,point) if self.previous is not None else None
        if self.previous is None or step>85:
            self.streak=1;self.motion_transitions=0;reason='confirming'
        else:
            self.streak+=1
            motion=self._motion(image,point);info['motion']=motion
            if not motion['reliable']:
                self.motion_transitions=0;reason='motion_unreliable'
            elif motion['residual_source']<motion['threshold_source']:
                self.motion_transitions=0;reason='background_rigid'
            else:
                self.motion_transitions+=1;reason='confirming'
        self.previous=point;self.previous_box=best['bbox'];self.previous_image=image.copy()
        self.previous_people=measured_people
        accepted=self.streak>=3 and self.motion_transitions>=2
        info.update(streak=self.streak,motion_transitions=self.motion_transitions,
                    source_step=step,reason='observed' if accepted else reason)
        self.last=info
        if not accepted:return _unknown()
        return dict(state='observed',x=point[0],y=point[1],bbox=list(best['bbox']),
                    confidence=best['confidence'],origin='guarded_airborne_017')
