"""Experimental current-measurement recovery gated by patch appearance scores.

The harvester supplies non-green-context small-white proposals from two models.
No image, ground truth, predicted position or production import is used here.
"""
from collections.abc import Mapping
import math
from numbers import Integral, Real


POLICY=dict(minimum_raw_confidence=.10,minimum_stronger_raw_confidence=.20,
    minimum_pair_iou=.4,maximum_pair_center_distance=8,
    appearance_ambiguity_margin=.05,competing_center_distance=20,
    confirmation_frames=3,maximum_source_step=85,
    input_scope='harvester_prefiltered_non_green_small_white')


def _unknown():
    return dict(state='unknown',x=None,y=None,bbox=None,confidence=None,
                appearance_score=None,origin=None)


def _point(box):
    return (box[0]+(box[2]-box[0])/2,box[1]+(box[3]-box[1])/2)


def _candidate(row,threshold):
    if not isinstance(row,Mapping):return None
    try:
        value=row['bbox']
        if isinstance(value,(str,bytes)) or len(value)!=4:return None
        box=tuple(float(v) for v in value)
        if isinstance(row['confidence'],bool) or isinstance(row['appearance_score'],bool):return None
        confidence=float(row['confidence']);score=float(row['appearance_score'])
    except (TypeError,ValueError,KeyError,OverflowError):return None
    width,height=box[2]-box[0],box[3]-box[1]
    if (not all(math.isfinite(v) for v in (*box,width,height,confidence,score))
            or width<=0 or height<=0 or not .10<=confidence<=1
            or not threshold<=score<=1):return None
    return dict(bbox=box,confidence=confidence,appearance_score=score)


def _iou(a,b):
    intersection=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if math.isfinite(union) and union>0 else 0.


class ScoredBallRecovery:
    """Emit an original measured candidate after three matching current frames."""
    def __init__(self,threshold):
        if (isinstance(threshold,bool) or not isinstance(threshold,Real)
                or not math.isfinite(threshold) or not 0<=threshold<=1):
            raise ValueError('Appearance threshold must be finite and in[0,1]')
        self.threshold=float(threshold)
        self.reset()

    def reset(self):
        self.last_frame=None
        self.previous=None
        self.streak=0
        self.last={}

    def _clear(self):
        self.previous=None;self.streak=0

    def update(self,frame,first,second,cut=False):
        if isinstance(frame,bool) or not isinstance(frame,Integral) or frame<0:
            raise ValueError('Frame must be a nonnegative integer')
        frame=int(frame)
        if self.last_frame is not None and frame<=self.last_frame:
            raise ValueError('Recovery frames must strictly increase')
        if not isinstance(cut,bool):raise ValueError('cut must be boolean')
        first,second=list(first),list(second)
        reset=cut or (self.last_frame is not None and frame!=self.last_frame+1)
        if reset:self._clear()
        self.last_frame=frame
        a=[candidate for row in first if (candidate:=_candidate(row,self.threshold)) is not None]
        b=[candidate for row in second if (candidate:=_candidate(row,self.threshold)) is not None]
        info=dict(frame=frame,input_candidates=[len(first),len(second)],
            eligible_candidates=[len(a),len(b)],threshold=self.threshold,
            input_scope=POLICY['input_scope'],pair_count=0,reset=bool(reset),
            streak=0,reason='no_valid_pair')
        pairs=[]
        for left in a:
            for right in b:
                strongest=max(left['confidence'],right['confidence'])
                if (strongest>=.20 and _iou(left['bbox'],right['bbox'])>=.4
                        and math.dist(_point(left['bbox']),_point(right['bbox']))<=8):
                    chosen=left if left['confidence']>=right['confidence'] else right
                    pairs.append((min(left['appearance_score'],right['appearance_score']),
                                  strongest,chosen,left,right))
        info['pair_count']=len(pairs)
        if not pairs:
            self._clear();self.last=info;return _unknown()
        pairs.sort(key=lambda pair:(-pair[0],-pair[1],*pair[2]['bbox']))
        score,_,chosen,left,right=pairs[0];point=_point(chosen['bbox'])
        if any(pair[0]>=score-.05 and math.dist(_point(pair[2]['bbox']),point)>20 for pair in pairs[1:]):
            self._clear();info['reason']='ambiguous_pairs';self.last=info;return _unknown()
        distance=math.dist(point,self.previous) if self.previous is not None else None
        self.streak=self.streak+1 if distance is not None and distance<=85 else 1
        self.previous=point
        accepted=self.streak>=3
        info.update(streak=self.streak,point=list(point),bbox=list(chosen['bbox']),
            pair_min_appearance_score=score,
            model_confidences=[left['confidence'],right['confidence']],
            model_appearance_scores=[left['appearance_score'],right['appearance_score']],
            source_step=distance if distance is None or math.isfinite(distance) else None,
            reason='observed' if accepted else 'confirming')
        self.last=info
        if not accepted:return _unknown()
        return dict(state='observed',x=point[0],y=point[1],bbox=list(chosen['bbox']),
            confidence=chosen['confidence'],appearance_score=chosen['appearance_score'],
            origin='scored_ball_recovery_018')
