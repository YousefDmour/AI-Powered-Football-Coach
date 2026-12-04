"""Check proposal audits retain rejected boxes without changing detector decisions."""
import copy
import numpy as np
from vision.track_ball import detect
from experiments.integrated.context_recovery_019 import context_candidate

class Values:
    def __init__(self,values):self.values=values
    def cpu(self):return self
    def tolist(self):return copy.deepcopy(self.values)

class Detector:
    def predict(self,*args,**kwargs):
        boxes=type('Boxes',(),dict(xyxy=Values([[20,20,30,30],[0,40,10,50]]),conf=Values([.6,.7])))()
        return [type('Result',(),dict(boxes=boxes))()]

def test_raw_audit_keeps_filtered_and_boundary_proposals_without_changing_selection():
    image=np.zeros((100,100,3),np.uint8);detector=Detector();raw=[]
    original=detect(detector,image,ball_class=0,edge_guard=True)
    audited=detect(detector,image,ball_class=0,edge_guard=True,raw_candidates=raw)
    assert original==audited==[]
    assert len(raw)==2 and raw[1]['bbox']==[0,40,10,50] and raw[0]['confidence']==.6

def test_context_recovery_allows_dark_geometry_but_rejects_bad_shape_and_edge():
    image=np.zeros((100,100,3),np.uint8)
    assert context_candidate(image,[20,20,30,30])
    for box in ([0,20,10,30],[20,20,70,70],[20,20,21,21],[20,20,22,40],[float('nan'),20,30,30]):
        assert not context_candidate(image,box)

def test_green_white_ball_already_accepted_does_not_enter_context_fallback():
    image=np.full((100,100,3),(0,160,0),np.uint8);image[20:30,20:30]=255
    assert not context_candidate(image,[20,20,30,30])

def context_fixture(tmp_path):
    import hashlib,json
    import pandas as pd
    source=tmp_path/'source.mp4';source.write_bytes(b'fixed source bytes')
    checkpoint=tmp_path/'classifier.pt';checkpoint.write_bytes(b'fixed model bytes')
    folder=tmp_path/'detector';folder.mkdir();tracks=folder/'ball_tracks.csv'
    pd.DataFrame([dict(source_frame=n,time_seconds=n/25,state='observed' if n==1 else 'unknown',
        x=80 if n==1 else None,y=90 if n==1 else None,confidence=.7 if n==1 else None,origin='primary' if n==1 else None)
        for n in range(3)]).to_csv(tracks,index=False)
    (folder/'summary.json').write_text(json.dumps(dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())))
    from experiments.integrated.context_recovery_019 import POLICY
    candidate=dict(bbox=[20,20,30,30],confidence=.5,appearance_score=.999)
    scored=tmp_path/'scored.json'
    scored.write_text(json.dumps(dict(baseline_tracks=str(tracks),baseline_tracks_sha256=hashlib.sha256(tracks.read_bytes()).hexdigest(),
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),patch_checkpoint=str(checkpoint),
        patch_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),selected_threshold=.95,policy=POLICY,
        records=[dict(source_frame=n,first=[candidate],second=[candidate],cut=False) for n in range(3)])))
    return scored,source,tracks

def test_context_addition_requires_current_pair_and_preserves_existing_observation(tmp_path):
    import pandas as pd
    from experiments.integrated.context_recovery_019 import apply
    scored,source,tracks=context_fixture(tmp_path);output=tmp_path/'trial'
    summary=apply(scored,.95,output);before=pd.read_csv(tracks);after=pd.read_csv(output/'ball_tracks.csv')
    assert after.state.tolist()==['unknown','observed','observed']
    assert after.loc[1,['x','y','confidence','origin']].tolist()==before.loc[1,['x','y','confidence','origin']].tolist()
    assert after.loc[2,['x','y']].tolist()==[25,25] and summary['patch_added_frames']==1

def test_context_apply_refuses_test_selected_threshold_and_changed_source(tmp_path):
    import pytest
    from experiments.integrated.context_recovery_019 import apply
    scored,source,tracks=context_fixture(tmp_path)
    with pytest.raises(ValueError,match='frozen game9 threshold'):apply(scored,.9,tmp_path/'bad_threshold')
    source.write_bytes(b'changed content at the same path')
    with pytest.raises(ValueError,match='Source changed'):apply(scored,.95,tmp_path/'bad_source')

def test_context_overlay_preserves_long_original_csv_field_strings(tmp_path):
    import csv,json,hashlib
    from experiments.integrated.context_recovery_019 import apply
    scored,source,tracks=context_fixture(tmp_path)
    tracks.write_text(tracks.read_text().replace('80.0','481.34735107421875',1))
    data=json.loads(scored.read_text());data['baseline_tracks_sha256']=hashlib.sha256(tracks.read_bytes()).hexdigest();scored.write_text(json.dumps(data))
    with tracks.open(newline='') as stream:before=list(csv.DictReader(stream))
    output=tmp_path/'trial';apply(scored,.95,output)
    with (output/'ball_tracks.csv').open(newline='') as stream:after=list(csv.DictReader(stream))
    assert before[1]==after[1] and after[1]['x']=='481.34735107421875'
