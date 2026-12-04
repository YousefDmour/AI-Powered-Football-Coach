"""Causal fusion of two measured ball streams, with primary-first recovery."""
import math


class BallFusion:
    def __init__(self, confidence=.2, confirmations=3, max_step=85):
        if not 0<=confidence<=1 or type(confirmations) is not int or confirmations<2 or not math.isfinite(max_step) or max_step<=0:
            raise ValueError('Invalid fusion parameters')
        self.confidence=confidence;self.confirmations=confirmations;self.max_step=max_step
        self.previous=None;self.streak=0;self.last_frame=None

    @staticmethod
    def position(row):
        if row.get('state')!='observed':return None
        try:point=tuple(float(row[k]) for k in ('x','y'))
        except (KeyError,ValueError,TypeError):return None
        return point if all(math.isfinite(v) and v>=0 for v in point) else None

    def update(self, frame, primary, recovery, cut=False):
        if self.last_frame is not None and frame<=self.last_frame:
            raise ValueError('Fusion frames must increase')
        if cut or self.last_frame is None or frame!=self.last_frame+1:
            self.previous=None;self.streak=0
        self.last_frame=frame
        point=self.position(recovery)
        try:confidence=float(recovery.get('confidence') or 0)
        except (TypeError,ValueError):confidence=0
        if not math.isfinite(confidence) or confidence<self.confidence:point=None
        if point:
            self.streak=self.streak+1 if self.previous and math.dist(point,self.previous)<=self.max_step else 1
        else:self.streak=0
        self.previous=point
        primary_point=self.position(primary)
        disagreement=bool(primary_point and point and math.dist(primary_point,point)>20)
        if primary_point:
            return {**primary,'origin':'primary_model','model_disagreement':disagreement}
        if point and self.streak>=self.confirmations:
            return {**recovery,'origin':'expanded_recovery','model_disagreement':False}
        return dict(state='unknown',x=None,y=None,confidence=None,bbox=None,origin=None,model_disagreement=False)


class DemandBallFusion:
    """Defer recovery inference until needed; reconstruct bounded past evidence.

    RecentAssociation depends on four frames and BallFusion confirms three
    outputs, so six buffered frames reproduce the current fusion decision.
    The measurement callback must reset its tracker via reset_measurement.
    No buffered result is emitted retroactively.
    """
    def __init__(self, measure, reset_measurement):
        from collections import deque
        self.measure=measure;self.reset_measurement=reset_measurement
        self.buffer=deque(maxlen=6);self.fusion=BallFusion()
        self.last_input=None;self.last_measured=None;self.measured_frames=0

    def update(self, frame, primary, image, players, cut=False):
        if self.last_input is not None and frame<=self.last_input:
            raise ValueError('Demand fusion frames must increase')
        discontinuity=self.last_input is not None and frame!=self.last_input+1
        if cut or discontinuity:
            self.buffer.clear();self.last_measured=None
            self.fusion=BallFusion();self.reset_measurement()
        self.last_input=frame
        self.buffer.append((frame,dict(primary),image,players))
        if BallFusion.position(primary):
            return {**primary,'origin':'primary_model','model_disagreement':None}
        if self.last_measured is None or frame-self.last_measured>6:
            self.fusion=BallFusion();self.reset_measurement()
            pending=list(self.buffer)
        else:
            pending=[row for row in self.buffer if row[0]>self.last_measured]
        result=None
        for number,first,pixels,people in pending:
            recovery=self.measure(number,pixels,people)
            result=self.fusion.update(number,first,recovery)
            self.last_measured=number;self.measured_frames+=1
        return result
