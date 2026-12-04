"""Release integrity and actual patch adapter behavior without detector/GPU inference."""
import copy
import hashlib
import json
import numpy as np
import pytest
import torch
from vision.ball_patch_recovery import PatchRecovery,ScoredBallRecovery


def config(tmp_path,**overrides):
    checkpoint=tmp_path/'best.pt';checkpoint.write_bytes(b'reviewed checkpoint bytes')
    data=dict(schema='ball_patch_recovery_018',primary_sha256='primary',fusion_sha256='fusion',checkpoint='best.pt',checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),appearance_threshold=.9)
    data.update(overrides);path=tmp_path/'config.json';path.write_text(json.dumps(data));return path,checkpoint


def test_wrong_ball_models_are_rejected_before_loading_weights(tmp_path):
    path,_=config(tmp_path)
    with pytest.raises(ValueError,match='evaluated ball checkpoints'):PatchRecovery(path,'other','fusion')


def test_replaced_patch_weights_are_rejected_before_loading(tmp_path):
    path,checkpoint=config(tmp_path);checkpoint.write_bytes(b'replaced bytes at same path')
    with pytest.raises(ValueError,match='checkpoint hash mismatch'):PatchRecovery(path,'primary','fusion')


class FixedScore:
    def __init__(self,logit):self.logit=logit;self.seen=[]
    def __call__(self,tensor):
        self.seen.append((tuple(tensor.shape),float(tensor.min()),float(tensor.max())))
        return torch.full((len(tensor),),self.logit,device=tensor.device)


def adapter(logit):
    recovery=object.__new__(PatchRecovery);recovery.device=torch.device('cpu');recovery.model=FixedScore(logit);recovery.association=ScoredBallRecovery(.9);recovery.classified_patches=0;recovery.classification_frames=0;recovery.last={};return recovery


def proposals():
    return [dict(bbox=[20.,20.,30.,30.],confidence=.4)],[dict(bbox=[20.,20.,30.,30.],confidence=.3)]


def test_actual_adapter_requires_current_scored_measurements_and_keeps_geometry():
    recovery=adapter(8.);first,second=proposals();before=copy.deepcopy((first,second));image=np.zeros((100,100,3),np.uint8)
    assert recovery.update(0,image,first,second)['state']=='unknown'
    assert recovery.update(1,image,first,second)['state']=='unknown'
    result=recovery.update(2,image,first,second)
    assert result['bbox']==first[0]['bbox'] and result['confidence']==.4
    assert (first,second)==before and 'appearance_score' not in first[0]
    assert recovery.classified_patches==6 and recovery.model.seen[0][0]==(2,3,96,96)
    assert recovery.update(3,image,[],[])['state']=='unknown'
    assert recovery.update(4,image,first,second)['state']=='unknown'


def test_low_appearance_score_never_bypasses_gate_even_with_strong_raw_detection():
    recovery=adapter(0.);first,second=proposals();first[0]['confidence']=.99;second[0]['confidence']=.98
    for frame in range(5):assert recovery.update(frame,np.zeros((100,100,3),np.uint8),first,second)['state']=='unknown'


def test_demand_reset_clears_confirmation_before_replaying_past_frames():
    recovery=adapter(8.);a,b=proposals();image=np.zeros((100,100,3),np.uint8)
    for n in range(3):result=recovery.update(n,image,a,b)
    assert result['state']=='observed'
    recovery.reset();assert recovery.update(0,image,a,b)['state']=='unknown'
    assert recovery.classified_patches==8

def test_deferred_six_frame_history_matches_full_patch_confirmation_across_cuts():
    from vision.ball_fusion import DemandBallFusion
    full=ScoredBallRecovery(.9);deferred=ScoredBallRecovery(.9);cached={};current=[-1]
    def missing():return dict(state='unknown',x=None,y=None,confidence=None,bbox=None)
    def streams(n):
        if n%17 in (4,5):return [],[]
        x=50+n%40
        return [dict(bbox=[x,20,x+10,30],confidence=.5,appearance_score=.99)],[dict(bbox=[x,20,x+10,30],confidence=.4,appearance_score=.99)]
    def reset():deferred.reset();cached.clear()
    def measure(n,image,people):
        assert n<=current[0]
        a,b=streams(n);cached[n]=deferred.update(n,a,b)
        return missing()
    demand=DemandBallFusion(measure,reset)
    for n in list(range(60))+list(range(65,180)):
        current[0]=n;cut=n in (0,82,133)
        a,b=streams(n);full_patch=full.update(n,a,b,cut=cut)
        primary=dict(state='observed',x=500,y=500,confidence=.8,bbox=[495,495,505,505]) if n%29<18 else missing()
        base=demand.update(n,primary,None,[],cut=cut)
        expected=primary if primary['state']=='observed' else full_patch
        actual=base if base['state']=='observed' else cached.get(n,missing())
        assert (actual['state'],actual['x'],actual['y'])==(expected['state'],expected['x'],expected['y'])
