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


"""Small scratch CNN for measured ball-candidate patches; not a detector."""
import torch
from torch import nn

class BallPatchClassifier(nn.Module):
    def __init__(self):
        super().__init__();blocks=[];channels=3
        for width in (24,48,96,128):
            blocks.extend([nn.Conv2d(channels,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU(inplace=True),nn.MaxPool2d(2)])
            channels=width
        self.features=nn.Sequential(*blocks)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(128*9,64),nn.ReLU(inplace=True),nn.Dropout(.2),nn.Linear(64,1))
    def forward(self,x):return self.head(self.features(x)).squeeze(1)

def tensor_patches(patches,device):
    return torch.as_tensor(patches,device=device).permute(0,3,1,2).contiguous().float()/127.5-1


import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

def crop_patch(image,bbox):
    """Return96x96 uint8 BGR from fixed64px source context, reflect101 edges."""
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Patch source must be uint8 BGR')
    box=tuple(float(v) for v in bbox)
    if len(box)!=4 or not all(math.isfinite(v) for v in box) or box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError('Patch box must be finite and positive')
    x,y=(box[0]+box[2])/2,(box[1]+box[3])/2
    left,top=math.floor(x-32),math.floor(y-32);right,bottom=left+64,top+64
    h,w=image.shape[:2]
    pad_left,pad_top=max(0,-left),max(0,-top)
    pad_right,pad_bottom=max(0,right-w),max(0,bottom-h)
    padded=cv2.copyMakeBorder(image,pad_top,pad_bottom,pad_left,pad_right,cv2.BORDER_REFLECT_101)
    patch=padded[top+pad_top:bottom+pad_top,left+pad_left:right+pad_left]
    if patch.shape!=(64,64,3):raise ValueError('Incomplete source context')
    return cv2.resize(patch,(96,96),interpolation=cv2.INTER_LINEAR)


class PatchRecovery:
    """Optional release-bound patch classifier and causal measured-box gate."""
    def __init__(self,configuration,primary_sha256,fusion_sha256):
        self.configuration=Path(configuration)
        self.configuration_hash=hashlib.sha256(self.configuration.read_bytes()).hexdigest()
        settings=json.loads(self.configuration.read_text(encoding='utf-8'))
        if settings.get('schema')!='ball_patch_recovery_018':raise ValueError('Unknown patch recovery schema')
        if settings.get('primary_sha256')!=primary_sha256 or settings.get('fusion_sha256')!=fusion_sha256:
            raise ValueError('Patch recovery requires the evaluated ball checkpoints')
        checkpoint=Path(settings['checkpoint'])
        if not checkpoint.is_absolute():checkpoint=self.configuration.parent/checkpoint
        with checkpoint.open('rb') as stream:checkpoint_hash=hashlib.file_digest(stream,'sha256').hexdigest()
        if checkpoint_hash!=settings['checkpoint_sha256']:raise ValueError('Patch checkpoint hash mismatch')
        self.threshold=float(settings['appearance_threshold'])
        self.association=ScoredBallRecovery(self.threshold)
        self.device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.model=BallPatchClassifier().to(self.device)
        state=torch.load(checkpoint,map_location=self.device,weights_only=True)
        if state.get('architecture')!='BallPatchClassifier96BGR':raise ValueError('Unknown patch network architecture')
        self.model.load_state_dict(state['state_dict']);self.model.eval()
        self.checkpoint_hash=checkpoint_hash;self.checkpoint=str(checkpoint.resolve())
        self.classified_patches=0;self.classification_frames=0;self.last={}

    def reset(self):
        self.association.reset();self.last={}

    def update(self,frame,image,first,second):
        first,second=[dict(c) for c in first],[dict(c) for c in second]
        all_candidates=first+second
        for candidate in all_candidates:candidate['appearance_score']=0.
        selected=[c for c in all_candidates if float(c['confidence'])>=.10]
        if selected:
            patches=np.stack([crop_patch(image,c['bbox']) for c in selected])
            with torch.inference_mode():scores=self.model(tensor_patches(patches,self.device)).sigmoid().cpu().tolist()
            for candidate,score in zip(selected,scores):candidate['appearance_score']=float(score)
            self.classified_patches+=len(selected)
        self.classification_frames+=1
        result=self.association.update(frame,first,second)
        self.last=dict(self.association.last,first=first,second=second)
        return result

    def metadata(self):
        return dict(configuration=str(self.configuration.resolve()),configuration_sha256=self.configuration_hash,checkpoint=self.checkpoint,
                    checkpoint_sha256=self.checkpoint_hash,appearance_threshold=self.threshold,
                    classified_patches=self.classified_patches,classification_frames=self.classification_frames,
                    limits='Experimental non-green-context recovery. Appearance score is not a calibrated probability; current measured boxes only.')
