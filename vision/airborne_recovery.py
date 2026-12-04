"""Conservative agreement of current small white-ball measurements off the pitch."""
import math
import cv2
import numpy as np
from vision.ball_tracking import center
from vision.ball_quality import horizontal_box_visible


def small_white_ball(image, box):
    if len(box)!=4 or not all(math.isfinite(v) for v in box):return False
    left,top,right,bottom=box;width,height=right-left,bottom-top
    if not (3<=width<=36 and 3<=height<=36 and .4<=width/height<=2.5):return False
    if not horizontal_box_visible(image.shape[1],box):return False
    patch=image[max(0,int(top)):min(image.shape[0],math.ceil(bottom)),max(0,int(left)):min(image.shape[1],math.ceil(right))]
    if not patch.size:return False
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    return float(np.mean((hsv[:,:,1]<=100)&(hsv[:,:,2]>=155)))>=.2


class OffPitchRecovery:
    def __init__(self):self.reset()

    def reset(self):self.previous=None;self.streak=0;self.last_frame=None

    def update(self, first, second, *, frame=None, cut=False):
        if frame is not None:
            if self.last_frame is not None and frame<=self.last_frame:raise ValueError('Recovery frames must increase')
            if self.last_frame is not None and frame!=self.last_frame+1:self.previous=None;self.streak=0
            self.last_frame=frame
        if cut:self.previous=None;self.streak=0
        def valid(c):
            try:return len(c['bbox'])==4 and all(math.isfinite(float(v)) for v in c['bbox']) and c['bbox'][2]>c['bbox'][0] and c['bbox'][3]>c['bbox'][1] and math.isfinite(float(c['confidence']))
            except (KeyError,TypeError,ValueError):return False
        first=[c for c in first if valid(c)];second=[c for c in second if valid(c)]
        pairs=[]
        for a in first:
            for b in second:
                if min(a['confidence'],b['confidence'])>=.2 and max(a['confidence'],b['confidence'])>=.35 and math.dist(center(a['bbox']),center(b['bbox']))<=8:
                    pairs.append(a if a['confidence']>=b['confidence'] else b)
        pairs.sort(key=lambda c:c['confidence'],reverse=True)
        best=pairs[0] if pairs else None
        if best and any(c['confidence']>=best['confidence']-.1 and math.dist(center(c['bbox']),center(best['bbox']))>20 for c in pairs[1:]):best=None
        point=center(best['bbox']) if best else None
        if not point:self.previous=None;self.streak=0
        else:
            self.streak=self.streak+1 if self.previous and math.dist(point,self.previous)<=85 else 1
            self.previous=point
        if point and self.streak>=3:
            return dict(state='observed',x=point[0],y=point[1],confidence=best['confidence'],bbox=best['bbox'],origin='off_pitch_agreement')
        return dict(state='unknown',x=None,y=None,confidence=None,bbox=None,origin=None)


# Compatibility for the first development probe; this rule does not prove flight.
AirborneRecovery = OffPitchRecovery
