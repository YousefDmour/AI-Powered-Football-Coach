"""Causal optical-flow reassociation of measured person detections.

Flow and velocity only project search boxes. Every emitted box is a copied
current detection; missing detections never produce rows or coordinates.
"""
from dataclasses import dataclass
import math

import cv2
import lap
import numpy as np


@dataclass
class _Track:
    identifier: str
    measured_box: np.ndarray
    projected_box: np.ndarray
    measured_frame: int
    velocity: np.ndarray
    strong_team: str | None


def _box(row):
    try:
        value = np.asarray([float(row[key]) for key in ('x1','y1','x2','y2')], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError('Person boxes require finite numeric coordinates') from error
    if not np.isfinite(value).all() or value[2] <= value[0] or value[3] <= value[1]:
        raise ValueError('Person boxes require finite positive width and height')
    return value


def _center(box):
    return (box[:2] + box[2:]) / 2


def _strong_team(row):
    try:
        support = float(row.get('shirt_support', 0))
    except (TypeError, ValueError, OverflowError):
        return None
    team = row.get('raw_team')
    return team if team in ('team_a','team_b') and math.isfinite(support) and .6 <= support <= 1 else None


def _gray(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError('Flow requires a uint8 image')
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] in (3,4):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError('Flow requires grayscale, BGR, or BGRA image data')
    if min(gray.shape) < 2:
        raise ValueError('Flow image dimensions must be at least two pixels')
    return np.ascontiguousarray(gray)


class FlowPlayerTracker:
    """Reassociate current boxes using torso feature motion and gated LAPJV.

    Kit conflict rejection uses only the latest measured raw shirt observation,
    never a forced team label. IDs are anonymous and namespaced after cuts or
    frame discontinuities. This is not biometric/player-name identification.
    """

    def __init__(self, fps, max_gap_seconds=.4):
        if (isinstance(fps, bool) or not isinstance(fps, (int,float))
                or not math.isfinite(fps) or fps <= 0):
            raise ValueError('fps must be finite and positive')
        if (isinstance(max_gap_seconds, bool) or not isinstance(max_gap_seconds, (int,float))
                or not math.isfinite(max_gap_seconds) or max_gap_seconds < 0):
            raise ValueError('max_gap_seconds must be finite and nonnegative')
        self.fps = float(fps)
        self.max_gap_frames = max(1, math.ceil(fps * max_gap_seconds))
        self.last_frame = None
        self.previous_gray = None
        self.segment = 0
        self.next_identifier = 0
        self.tracks = []

    def _clear(self):
        self.tracks = []
        self.previous_gray = None
        self.segment += 1
        self.next_identifier = 0

    def _features(self, gray, box):
        left,top,right,bottom = box
        width,height = right-left,bottom-top
        x1=max(0,math.floor(left+.15*width));x2=min(gray.shape[1],math.ceil(right-.15*width))
        y1=max(0,math.floor(top+.15*height));y2=min(gray.shape[0],math.ceil(top+.75*height))
        if x2-x1 < 2 or y2-y1 < 2:
            return None
        points = cv2.goodFeaturesToTrack(gray[y1:y2,x1:x2], maxCorners=12,
                                        qualityLevel=.01, minDistance=3, blockSize=3)
        if points is None:
            return None
        points = points.reshape(-1,2) + np.asarray([x1,y1],np.float32)
        # A fixed geometric order keeps batched correspondence reproducible.
        order = np.lexsort((points[:,0],points[:,1]))
        return np.ascontiguousarray(points[order],dtype=np.float32)

    def _project(self, gray):
        projected = [track.projected_box + np.tile(track.velocity,2) for track in self.tracks]
        if self.previous_gray is None or not self.tracks:
            return projected
        points, spans = [], []
        offset = 0
        for index,track in enumerate(self.tracks):
            try:
                features = self._features(self.previous_gray,track.projected_box)
            except cv2.error:
                features = None
            if features is not None and len(features) >= 3:
                points.append(features);spans.append((index,offset,offset+len(features)))
                offset += len(features)
        if not points:
            return projected
        before = np.concatenate(points).reshape(-1,1,2)
        try:
            after,status,error = cv2.calcOpticalFlowPyrLK(
                self.previous_gray,gray,before,None,winSize=(21,21),maxLevel=3)
            if after is None or status is None or error is None:
                return projected
            back,back_status,_ = cv2.calcOpticalFlowPyrLK(
                gray,self.previous_gray,after,None,winSize=(21,21),maxLevel=3)
            if back is None or back_status is None:
                return projected
        except cv2.error:
            return projected
        initial=before.reshape(-1,2);current=after.reshape(-1,2);returned=back.reshape(-1,2)
        valid = ((status.ravel()==1) & (back_status.ravel()==1)
                 & np.isfinite(current).all(axis=1) & np.isfinite(returned).all(axis=1)
                 & np.isfinite(error.ravel()) & (error.ravel()<=30)
                 & (np.linalg.norm(returned-initial,axis=1)<=1.5))
        for index,start,end in spans:
            keep = valid[start:end]
            if int(keep.sum()) >= 3:
                motion = np.median((current-initial)[start:end][keep],axis=0)
                projected[index] = self.tracks[index].projected_box + np.tile(motion,2)
        return projected

    @staticmethod
    def _cost(projected, boxes, tracks, rows):
        cost = np.full((len(projected),len(boxes)),1e6,dtype=np.float64)
        for i,search in enumerate(projected):
            search_height=search[3]-search[1]
            area=(search[2]-search[0])*search_height
            for j,box in enumerate(boxes):
                height=box[3]-box[1]
                ratio=height/search_height
                distance=float(np.linalg.norm(_center(search)-_center(box))) / search_height
                overlap_width=max(0,min(search[2],box[2])-max(search[0],box[0]))
                overlap_height=max(0,min(search[3],box[3])-max(search[1],box[1]))
                intersection=overlap_width*overlap_height
                union=area+(box[2]-box[0])*height-intersection
                overlap=intersection/union if union>0 else 0
                team=_strong_team(rows[j])
                conflict=tracks[i].strong_team and team and tracks[i].strong_team!=team
                if .5 <= ratio <= 2 and (overlap >= .1 or distance <= .45) and not conflict:
                    cost[i,j]=.65*(1-overlap)+.35*min(distance,1)
        return cost

    def update(self, frame_number, image, rows, cut=False):
        if isinstance(frame_number,bool) or not isinstance(frame_number,(int,np.integer)) or frame_number<0:
            raise ValueError('frame_number must be a nonnegative integer')
        frame_number=int(frame_number)
        if self.last_frame is not None and frame_number<=self.last_frame:
            raise ValueError('Flow frames must increase')
        gray=_gray(image)
        copied=[dict(row) for row in rows]
        boxes=[_box(row) for row in copied]
        for row in copied:
            if 'source_frame' in row:
                try:
                    number=float(row['source_frame'])
                except (TypeError,ValueError,OverflowError) as error:
                    raise ValueError('Invalid detection source frame') from error
                if not math.isfinite(number) or number!=frame_number:
                    raise ValueError('Detection source frame does not match the image')
        discontinuity=self.last_frame is not None and frame_number!=self.last_frame+1
        changed_shape=self.previous_gray is not None and self.previous_gray.shape!=gray.shape
        if cut or discontinuity or changed_shape:
            self._clear()
        self.tracks=[track for track in self.tracks if frame_number-track.measured_frame<=self.max_gap_frames]
        projected=self._project(gray)
        matched={}
        if self.tracks and boxes:
            cost=self._cost(projected,boxes,self.tracks,copied)
            # Large unmatched penalty maximizes valid match cardinality before
            # minimizing the bounded [0,1] motion/IoU cost. Invalid gates stay out.
            _,assignment,_=lap.lapjv(cost,extend_cost=True,cost_limit=1e5)
            matched={int(column):index for index,column in enumerate(assignment)
                     if column>=0 and cost[index,column]<1e6}
        for index,track in enumerate(self.tracks):
            track.projected_box=projected[index]
        for index,(row,box) in enumerate(zip(copied,boxes)):
            if index in matched:
                track=self.tracks[matched[index]]
                elapsed=frame_number-track.measured_frame
                velocity=(_center(box)-_center(track.measured_box))/elapsed
                limit=box[3]-box[1]
                length=float(np.linalg.norm(velocity))
                if length>limit:
                    velocity=velocity*(limit/length)
                track.velocity=velocity
                track.measured_box=box.copy();track.projected_box=box.copy()
                track.measured_frame=frame_number;track.strong_team=_strong_team(row)
            else:
                self.next_identifier+=1
                track=_Track(f'flow{self.segment}:{self.next_identifier}',box.copy(),box.copy(),
                             frame_number,np.zeros(2,np.float64),_strong_team(row))
                self.tracks.append(track)
            row['track_id']=track.identifier
        self.last_frame=frame_number
        self.previous_gray=gray.copy()
        return copied
