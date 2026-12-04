"""A third detector may add measured observations, never rewrite the baseline."""
import copy
import hashlib
import random
import subprocess
import sys
from pathlib import Path

import pytest

from vision import ball_additional_recovery as module
from vision.ball_fusion import BallFusion
from vision.ball_tracking import CrossScaleAssociation, outside_people, recover_closeup


def missing(**metadata):
    return dict(state='unknown',x=None,y=None,bbox=None,confidence=None,origin=None,**metadata)


def observed(x=400, **metadata):
    return dict(state='observed',x=x,y=200,bbox=[x-4,196,x+4,204],confidence=.8,
                origin='existing_010_recovery',model_disagreement=True,**metadata)


def box(x=100, confidence=.8):
    return dict(bbox=[x-4,96,x+4,104],confidence=confidence)


def payload(n, primary=None, secondary=None, large=None):
    a = [box(100+n)] if primary is None else primary
    b = [box(100+n)] if secondary is None else secondary
    return dict(frame=n, scales={960:copy.deepcopy(a),1280:copy.deepcopy(b)},
                closeups={960:copy.deepcopy(large or []),1280:copy.deepcopy(large or [])})


def adapter(tmp_path, monkeypatch, recover_closeups=True):
    checkpoint=tmp_path/'ball019.pt';checkpoint.write_bytes(b'frozen local 019 weights; fake CPU detector')
    fake=type('Detector',(),dict(names={0:'ball'}))()
    monkeypatch.setattr(module,'_load_detector',lambda path:fake)
    calls=[]
    def detect(detector,image,*,imgsz,ball_class,closeups,edge_guard):
        assert detector is fake and ball_class==0 and edge_guard is True
        assert imgsz in (960,1280)
        calls.append((image['frame'],imgsz))
        if closeups is not None:closeups.extend(copy.deepcopy(image['closeups'][imgsz]))
        return copy.deepcopy(image['scales'][imgsz])
    monkeypatch.setattr(module,'_detect',detect)
    return module.AdditionalBallRecovery(checkpoint,recover_closeups=recover_closeups),calls,checkpoint


def test_import_is_lightweight_and_does_not_import_detector_or_torch():
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-B','-c',
        "import sys; import vision.ball_additional_recovery; assert 'torch' not in sys.modules; assert 'ultralytics' not in sys.modules"],
        cwd=root,capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_existing_observations_preserve_every_field_and_buffer_without_inference(tmp_path,monkeypatch):
    recovery,calls,_=adapter(tmp_path,monkeypatch)
    baseline=[]
    for n in range(30):
        old=observed(400+n,nested=dict(unchanged=[1,2]),candidate_count=7)
        baseline.append(copy.deepcopy(old))
        result=recovery.update(n,old,payload(n),[])
        assert result is old and result==baseline[-1]
    assert calls==[] and recovery.measurement_count==0
    old=missing(custom='preserve this')
    result=recovery.update(30,old,payload(30),[])
    assert result['origin']=='additional_recovery_019' and result['x']==130
    assert [n for n,size in calls if size==960]==list(range(25,31))
    assert all(row['emitted_at_frame']==30 and row['source_frame']<=30 for row in recovery.measurements)
    assert all(row['deferred_history'] for row in recovery.measurements[:-1])
    assert recovery.last['measurement']['source_frame']==30
    assert recovery.last['candidates'][0]['bbox']==[126,96,134,104]
    assert result['custom']=='preserve this' and old['state']=='unknown'


def test_unknown_outputs_are_original_objects_until_current_confirmation_and_missing_resets(tmp_path,monkeypatch):
    recovery,_,_=adapter(tmp_path,monkeypatch)
    for n in range(2):
        baseline=missing(reason='not yet confirmed')
        assert recovery.update(n,baseline,payload(n),[]) is baseline
    result=recovery.update(2,missing(),payload(2),[])
    assert result['state']=='observed' and result['x']==102 and result['bbox']==[98,96,106,104]
    assert result['confidence']==.8 and result['origin']=='additional_recovery_019'
    baseline=missing(reason='no measured current ball')
    assert recovery.update(3,baseline,payload(3,[],[]),[]) is baseline
    assert recovery.last['candidates']==[]
    baseline=missing()
    assert recovery.update(4,baseline,payload(4),[]) is baseline


def test_cuts_and_source_gaps_clear_confirmation_and_never_read_future_frames(tmp_path,monkeypatch):
    recovery,_,_=adapter(tmp_path,monkeypatch)
    for n in range(3):result=recovery.update(n,missing(),payload(n),[])
    assert result['state']=='observed'
    for n in (3,4):
        baseline=missing();assert recovery.update(n,baseline,payload(n),[],cut=n==3) is baseline
    assert recovery.update(5,missing(),payload(5),[])['state']=='observed'
    for n in (8,9):
        baseline=missing();assert recovery.update(n,baseline,payload(n),[]) is baseline
    assert recovery.update(10,missing(),payload(10),[])['state']=='observed'
    assert all(row['source_frame']<=row['emitted_at_frame'] for row in recovery.measurements)
    with pytest.raises(ValueError,match='increase'):recovery.update(10,missing(),payload(10),[])


def test_measured_people_and_closeups_use_standard_current_scale_rules(tmp_path,monkeypatch):
    recovery,_,_=adapter(tmp_path,monkeypatch)
    recovery.update(0,missing(),payload(0),[[90,80,110,120]])
    record=recovery.measurements[-1]
    assert record['primary_scale'][0]['near_person'] is True
    assert record['secondary_scale'][0]['near_person'] is True
    large=[dict(bbox=[80,80,140,140],confidence=.8)]
    recovery.reset()
    for n in range(3):result=recovery.update(n,missing(),payload(n,[],[],large),[])
    assert result['state']=='observed' and result['bbox']==[80,80,140,140]
    assert recovery.last['measurement']['observation']['origin']=='closeup_cross_scale'
    other,_,_=adapter(tmp_path,monkeypatch,recover_closeups=False)
    for n in range(3):
        baseline=missing();assert other.update(n,baseline,payload(n,[],[],large),[]) is baseline


def test_weight_provenance_and_call_counts_are_actual_not_fps(tmp_path,monkeypatch):
    recovery,calls,checkpoint=adapter(tmp_path,monkeypatch)
    for n in range(4):recovery.update(n,missing(),payload(n),[])
    metadata=recovery.metadata()
    assert metadata['model_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert metadata['measurement_count']==4 and metadata['detector_predict_calls']==len(calls)==8
    assert metadata['unique_measured_source_frames']==4
    assert metadata['added_frames']==[2,3] and metadata['baseline_observed_fields_preserved']
    assert 'processing_fps' not in metadata


def test_deferred_six_frame_runtime_equals_full_real_association_over_generated_streams(tmp_path,monkeypatch):
    recovery,calls,_=adapter(tmp_path,monkeypatch)
    full_track=CrossScaleAssociation();full_fusion=BallFusion();rng=random.Random(42)
    last=None;added=0;closeup_added=0;frames=list(range(220))+list(range(226,500))
    for n in frames:
        cut=n in (0,82,133,301,420)
        if cut or last is None or n!=last+1:full_track.reset()
        candidates=[]
        for _ in range(2):
            confidence=rng.choice((.15,.25,.6,.8))
            candidates.append([] if rng.random()<.15 else [box(100+n%37,confidence)])
        large=[]
        if 45<=n%59<=50:
            candidates=[[],[]];large=[dict(bbox=[80,80,140,140],confidence=.8)]
        image=payload(n,*candidates,large)
        people=[[90,80,150,130]] if n%13==0 else []
        full_candidates=copy.deepcopy(candidates)
        for group in full_candidates:
            for row in group:row['near_person']=not outside_people(row['bbox'],people)
        measured=full_track.update(*full_candidates)
        if measured['state']!='observed':measured=recover_closeup(copy.deepcopy(large),copy.deepcopy(large)) or measured
        baseline=observed(400+n%19,native_metadata={'frame':n}) if (n//20)%3!=2 else missing(native_metadata={'frame':n})
        fused=full_fusion.update(n,baseline,measured,cut=cut)
        expected=baseline if baseline['state']=='observed' or fused['state']!='observed' else {
            **baseline,**fused,'origin':'additional_recovery_019','model_disagreement':False}
        actual=recovery.update(n,baseline,image,people,cut=cut)
        assert actual==expected, n
        if expected is baseline:assert actual is baseline
        if actual['origin']=='additional_recovery_019':
            added+=1
            current=recovery.last['measurement']
            assert current['source_frame']==n and actual['bbox']==current['observation']['bbox']
            closeup_added+=current['observation']['origin']=='closeup_cross_scale'
        last=n
    assert added>0 and closeup_added>0
    assert recovery.measurement_count<len(frames) and len(calls)==2*recovery.measurement_count


@pytest.mark.parametrize('kwargs',[dict(imgsz=1280),dict(imgsz=True),dict(recover_closeups=1)])
def test_unreviewed_configuration_fails_before_loading_weights(tmp_path,monkeypatch,kwargs):
    def forbidden(path):raise AssertionError('No detector load expected')
    monkeypatch.setattr(module,'_load_detector',forbidden)
    with pytest.raises(ValueError):module.AdditionalBallRecovery(tmp_path/'absent.pt',**kwargs)


def test_nonball_class_is_rejected_without_inference(tmp_path,monkeypatch):
    checkpoint=tmp_path/'notball.pt';checkpoint.write_bytes(b'local fake model')
    monkeypatch.setattr(module,'_load_detector',lambda _:type('D',(),dict(names={0:'person'}))())
    with pytest.raises(ValueError,match='class 0'):module.AdditionalBallRecovery(checkpoint)
