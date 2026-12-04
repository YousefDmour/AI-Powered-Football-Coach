"""Observed-only ball tracking: hidden or ambiguous means no reported position."""

import math
from collections import deque

import cv2
import numpy as np


def center(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def valid_ball(frame, box):
    """Reject implausible sizes and candidates outside a green pitch neighborhood."""
    x1,y1,x2,y2 = map(float,box)
    width,height=x2-x1,y2-y1
    if not 3 <= width <= 36 or not 3 <= height <= 36 or not .4 <= width/height <= 2.5:
        return False
    x,y=center(box)
    radius=max(14,int(max(width,height)*2))
    left,right=max(0,int(x)-radius),min(frame.shape[1],int(x)+radius)
    top,bottom=max(0,int(y)-radius),min(frame.shape[0],int(y)+radius)
    crop=frame[top:bottom,left:right]
    if not crop.size:return False
    ball_patch=frame[max(0,int(y1)):min(frame.shape[0],int(y2)+1),
                     max(0,int(x1)):min(frame.shape[1],int(x2)+1)]
    if not ball_patch.size:return False
    ball_hsv=cv2.cvtColor(ball_patch,cv2.COLOR_BGR2HSV)
    # This clip has a predominantly white ball; reject colored boots/flags.
    white=(ball_hsv[:,:,1]<=100)&(ball_hsv[:,:,2]>=155)
    if float(np.mean(white))<.20:return False
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    green=(hsv[:,:,0]>=35)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>=45)&(hsv[:,:,2]>=35)
    return float(np.mean(green)) >= .35


def outside_people(box, people, margin=5):
    """Abstain on detections inside/adjacent to people, including ambiguous feet."""
    x,y=center(box)
    return not any(left-margin<=x<=right+margin and top-margin<=y<=bottom+margin
                   for left,top,right,bottom in people)


class BallTrack:
    def __init__(self, max_step=75, max_gap=4, minimum_confidence=.06):
        self.max_step=max_step
        self.max_gap=max_gap
        self.minimum_confidence=minimum_confidence
        self.reset()

    def reset(self):
        self.last_position=None
        self.last_frame=None
        self.last_update=None
        self.hits=0
        self.trail=deque(maxlen=20)

    def update(self, frame_number, candidates, global_search=False):
        """Candidates are measured boxes. Motion gates never create output points."""
        if self.last_update is not None and frame_number <= self.last_update:
            raise ValueError("Ball frames must increase")
        if self.last_frame is not None and frame_number-self.last_frame > self.max_gap:
            self.reset()
        # A strong independent global detection may recover a lost/wrong local
        # search. It still needs another observed frame before being displayed.
        strongest=max(candidates,key=lambda item:item['confidence'],default=None)
        if global_search and strongest and strongest['confidence']>=.35 and self.last_position:
            if math.dist(center(strongest['bbox']),self.last_position)>self.max_step*2:
                self.reset()
                candidates=[strongest]
        self.last_update=frame_number
        ranked=[]
        gap=frame_number-self.last_frame if self.last_frame is not None else 1
        for candidate in candidates:
            confidence=float(candidate['confidence'])
            if confidence < self.minimum_confidence:continue
            point=center(candidate['bbox'])
            distance=math.dist(point,self.last_position) if self.last_position else 0
            if self.last_position and distance > self.max_step*min(gap,2):continue
            score=confidence-(.35*distance/(self.max_step*min(gap,2)) if self.last_position else 0)
            ranked.append((score,candidate,point))
        ranked.sort(key=lambda row:row[0],reverse=True)
        if len(ranked)>1 and ranked[0][0]-ranked[1][0]<.08 and math.dist(ranked[0][2],ranked[1][2])>20:
            ranked=[]
        if not ranked:
            self.hits=0
            self.trail.clear()
            return {'state':'unknown','x':None,'y':None,'confidence':None,'bbox':None}
        _,candidate,point=ranked[0]
        consecutive=self.last_frame is not None and frame_number==self.last_frame+1
        self.hits=self.hits+1 if consecutive else 1
        self.last_position,self.last_frame=point,frame_number
        if self.hits<2:
            self.trail.clear()
            return {'state':'pending','x':None,'y':None,'confidence':None,'bbox':None}
        self.trail.append((int(point[0]),int(point[1])))
        return {'state':'observed','x':point[0],'y':point[1],
                'confidence':candidate['confidence'],'bbox':candidate['bbox']}


class RecentAssociation:
    """Rank measured detections using paths ending in the current frame."""

    def __init__(self):
        self.frames = deque(maxlen=4)

    def reset(self):
        self.frames.clear()

    def update(self, candidates):
        candidates = [candidate for candidate in candidates if candidate["confidence"] >= .12]
        self.frames.append(candidates)
        paths = []
        for layer in self.frames:
            new_paths = []
            for candidate in layer:
                point = center(candidate["bbox"])
                weight = candidate["confidence"] - .10 - .12 * candidate["near_person"]
                best = (weight, (point,))
                for previous_score, points in paths:
                    distance = math.dist(points[-1], point)
                    if distance > 85:
                        continue
                    penalty = .16 * distance / 85
                    if len(points) >= 2:
                        predicted = tuple(2 * b - a for a, b in zip(points[-2], points[-1]))
                        penalty += .20 * min(1, math.dist(predicted, point) / 85)
                    score = previous_score + weight - penalty
                    if score > best[0]:
                        best = (score, (*points, point))
                new_paths.append(best)
            paths = new_paths
        ranked = sorted(
            ((score, candidate) for (score, points), candidate in zip(paths, candidates)
             if len(points) >= 2 and score >= .30 and candidate["confidence"] >= .12),
            key=lambda item: item[0], reverse=True,
        )
        if ranked and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= .08
                       or math.dist(center(ranked[0][1]["bbox"]), center(ranked[1][1]["bbox"])) <= 20):
            candidate = ranked[0][1]
            x, y = center(candidate["bbox"])
            return dict(state="observed", x=x, y=y, confidence=candidate["confidence"], bbox=candidate["bbox"])
        return dict(state="unknown", x=None, y=None, confidence=None, bbox=None)

class MultiDetectorAssociation:
    """Causal primary/large-input/recovery tracks, with explicit measurement origin.

    Every stream advances on every input frame, including when it is not selected.
    No stale or interpolated coordinate is returned for an empty current frame.
    """

    def __init__(self, recovery_confidence=.7):
        if not 0 <= recovery_confidence <= 1:
            raise ValueError('recovery_confidence must be in [0, 1]')
        self.recovery_confidence = recovery_confidence
        self.tracks = [RecentAssociation() for _ in range(3)]

    def reset(self):
        for track in self.tracks:
            track.reset()

    def update(self, primary, large_input, recovery):
        observations = [track.update(candidates) for track, candidates in
                        zip(self.tracks, (primary, large_input, recovery))]
        for index, (origin, observation) in enumerate(zip(
                ('primary', 'large_input', 'recovery'), observations)):
            if observation['state'] != 'observed':
                continue
            if index == 2 and observation['confidence'] < self.recovery_confidence:
                continue
            return {**observation, 'origin': origin}
        return dict(state='unknown', x=None, y=None, confidence=None, bbox=None, origin=None)

class CrossScaleAssociation:
    """Allow reacquisition when two current-frame scales strongly agree."""

    def __init__(self):
        self.tracks = [RecentAssociation(), RecentAssociation()]

    def reset(self):
        for track in self.tracks:
            track.reset()

    @staticmethod
    def strongest(candidates):
        good = sorted((c for c in candidates if c['confidence'] >= .5
                       and not c['near_person']), key=lambda c: c['confidence'], reverse=True)
        if not good:
            return None
        top = good[0]
        if any(c['confidence'] >= top['confidence'] - .15
               and math.dist(center(c['bbox']), center(top['bbox'])) > 20 for c in good[1:]):
            return None
        return top

    def update(self, primary, secondary):
        observations = [track.update(cs) for track, cs in zip(self.tracks, (primary, secondary))]
        for origin, observation in zip(('primary', 'large_input'), observations):
            if observation['state'] == 'observed':
                return {**observation, 'origin': origin}
        a, b = self.strongest(primary), self.strongest(secondary)
        if a and b and math.dist(center(a['bbox']), center(b['bbox'])) <= 8:
            x, y = center(a['bbox'])
            return dict(state='observed', x=x, y=y, confidence=a['confidence'],
                        bbox=a['bbox'], origin='cross_scale')
        return dict(state='unknown', x=None, y=None, confidence=None, bbox=None, origin=None)


def valid_closeup_ball(frame, box, confidence):
    """Large white-ball measurements; no pitch-background requirement for replays."""
    if not math.isfinite(confidence) or confidence < .55 or len(box) != 4:
        return False
    x1, y1, x2, y2 = map(float, box)
    if not all(map(math.isfinite, (x1, y1, x2, y2))):
        return False
    h, w = frame.shape[:2]
    bw, bh = x2-x1, y2-y1
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
            and 36 < min(bw, bh) <= max(bw, bh) <= .12 * min(w, h)
            and .65 <= bw / bh <= 1.5):
        return False
    patch = frame[int(y1):math.ceil(y2), int(x1):math.ceil(x2)]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return float(np.mean((hsv[:, :, 1] <= 100) & (hsv[:, :, 2] >= 155))) >= .20


def recover_closeup(primary, secondary):
    """Require unique, strong, overlapping detections at both current-frame scales.

    Inputs have passed valid_closeup_ball. No temporal extrapolation or possession
    inference is performed; callers retain any existing normal-field observation.
    """
    def unique(candidates):
        candidates = sorted(candidates, key=lambda c: c['confidence'], reverse=True)
        if not candidates:
            return None
        best = candidates[0]
        if any(c['confidence'] >= best['confidence'] - .15
               and math.dist(center(c['bbox']), center(best['bbox'])) > 20
               for c in candidates[1:]):
            return None
        return best
    a, b = unique(primary), unique(secondary)
    if not a or not b or min(a['confidence'], b['confidence']) < .55 or max(a['confidence'], b['confidence']) < .70:
        return None
    x1, y1, x2, y2 = a['bbox']
    u1, v1, u2, v2 = b['bbox']
    intersection = max(0, min(x2, u2)-max(x1, u1)) * max(0, min(y2, v2)-max(y1, v1))
    union = (x2-x1)*(y2-y1) + (u2-u1)*(v2-v1) - intersection
    if union <= 0 or intersection / union < .65:
        return None
    best = max((a, b), key=lambda c: c['confidence'])
    x, y = center(best['bbox'])
    return dict(state='observed', x=x, y=y, confidence=best['confidence'],
                bbox=best['bbox'], origin='closeup_cross_scale')
