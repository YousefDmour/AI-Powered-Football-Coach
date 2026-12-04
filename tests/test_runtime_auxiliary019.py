"""Cached baseline integrity and current auxiliary measurements, without GPU."""
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from experiments.integrated import runtime_auxiliary019 as module


class Capture:
    fps=25.
    frames=12
    def __init__(self,source):self.position=0;self.released=False
    def isOpened(self):return True
    def get(self,key):
        return self.fps if key==module.cv2.CAP_PROP_FPS else self.frames if key==module.cv2.CAP_PROP_FRAME_COUNT else self.position
    def set(self,key,value):self.position=int(value);return True
    def read(self):
        if self.position>=self.frames:return False,None
        image=np.full((8,8,3),self.position,np.uint8);self.position+=1;return True,image
    def release(self):self.released=True


class Engine:
    def __init__(self,add_at):self.add_at=add_at;self.last={};self.measurements=[];self.calls=[];self.future=False
    def update(self,n,old,image,people,cut=False):
        assert int(image[0,0,0])==n
        self.calls.append(dict(source_frame=n,people=copy.deepcopy(people),cut=cut))
        if n==self.add_at:
            result=dict(state='observed',x=25.,y=25.,confidence=.8,bbox=[20.,20.,30.,30.],origin='additional_recovery_019')
            observation=dict(result)
            record=dict(source_frame=n+1 if self.future else n,emitted_at_frame=n,observation=observation)
            self.measurements.append(record);self.last=dict(source_frame=n,added=True,measurement=record)
            return result
        self.last=dict(source_frame=n,added=False,measurement=None)
        if n==self.add_at+1:
            return dict(state='predicted',x=900.,y=900.,confidence=.99,origin='projection')
        return old
    def metadata(self):return dict(added_frames=[self.add_at],measurement_count=len(self.measurements))


class Values:
    def __init__(self,value):self.value=value
    def cpu(self):return self
    def tolist(self):return copy.deepcopy(self.value)


class PeopleDetector:
    def __init__(self):self.calls=[]
    def predict(self,image,**kwargs):
        self.calls.append((int(image[0,0,0]),kwargs))
        boxes=type('Boxes',(),dict(xyxy=Values([[1.,1.,5.,7.]])))()
        return [type('Result',(),dict(boxes=boxes))()]


def fixture(tmp_path,monkeypatch,*,legacy=False):
    source=tmp_path/'source.mp4';source.write_bytes(b'fixed source fixture bytes; decoder is stubbed')
    models={}
    for name in ('primary','fusion','person'):
        path=tmp_path/(name+'.pt');path.write_bytes((name+' fixed bytes').encode());models[name]=path
    run=tmp_path/'detector';checkpoint=run/'training/weights/best.pt';checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(b'completed019 best fixture')
    module.write_new(run/'trained_checkpoint.json',dict(sha256=module.digest(checkpoint),manifest_sha256=module.SOURCE_MANIFEST_SHA,checkpoint='training/weights/best.pt'))
    expected=dict(model_sha256=module.digest(models['primary']),fusion_model_sha256=module.digest(models['fusion']))
    monkeypatch.setattr(module,'DEFAULT_MODEL_HASHES',expected);monkeypatch.setattr(module,'DETECTOR_SHA',module.digest(checkpoint))
    monkeypatch.setattr(module,'PERSON_MODEL',models['person']);monkeypatch.setattr(module,'PERSON_SHA',module.digest(models['person']))
    start=0 if legacy else 2
    baseline=tmp_path/'baseline';baseline.mkdir()
    header=['source_frame']+([] if legacy else ['time_seconds'])+['state','x','y','confidence','origin','model_disagreement']
    rows=[]
    for n in range(start,start+4):
        row=dict(source_frame=str(n),state='observed' if n==start else 'unknown',x='481.34735107421875' if n==start else '',
            y='600.1234567890123456789' if n==start else '',confidence='0.812345678901234567' if n==start else '',
            origin='existing_010_recovery' if n==start else '',model_disagreement='True' if n==start else '')
        if not legacy:row['time_seconds']=repr(n/25)
        rows.append(row)
    with (baseline/'ball_tracks.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=header);writer.writeheader();writer.writerows(rows)
    summary=dict(source=str(source),source_sha256=module.digest(source),source_fps=25.,source_start_frame=start,processed_frames=4,
        model=str(models['primary']),fusion_model=str(models['fusion']),**expected,cached_players_csv=None,
        scene_cuts=[start+2],wall_seconds=42.,processing_fps=4/42,
        quality_mode='edge',search_mode='association_verified',imgsz=960,patch_recovery=None)
    if legacy:summary.update(pixel_identical_source=True,original_frame_offset=420)
    (baseline/'summary.json').write_text(json.dumps(summary))
    engine=Engine(start+1);person=PeopleDetector()
    monkeypatch.setattr(module.cv2,'VideoCapture',Capture)
    monkeypatch.setattr(module,'_make_auxiliary',lambda path:engine)
    monkeypatch.setattr(module,'_make_person_detector',lambda path:person)
    return dict(source=source,baseline=baseline,checkpoint=checkpoint,engine=engine,person=person,start=start,rows=rows,models=models)


def test_import_does_not_load_torch_or_ultralytics():
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-B','-c',"import sys; import experiments.integrated.runtime_auxiliary019; assert 'torch' not in sys.modules; assert 'ultralytics' not in sys.modules"],cwd=root,capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_actual_stage_preserves_cached_strings_ignores_projection_and_records_narrow_timing(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);before={p:p.read_bytes() for p in data['baseline'].iterdir()};out=tmp_path/'actual'
    report=module.run(data['baseline'],data['checkpoint'],out)
    with (out/'ball_tracks.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    assert rows[0]==data['rows'][0]
    assert rows[1]['state']=='observed' and rows[1]['x']=='25.0' and rows[1]['origin']=='additional_recovery_019'
    assert rows[2]['state']=='unknown' and rows[2]['x']==''
    assert [r['source_frame'] for r in data['engine'].calls]==list(range(data['start'],data['start']+4))
    assert data['engine'].calls[2]['cut'] and all(r['people']==[[1.,1.,5.,7.]] for r in data['engine'].calls)
    assert len(data['person'].calls)==4 and all(r[1]['classes']==[0] and r[1]['conf']==.2 and r[1]['imgsz']==1280 for r in data['person'].calls)
    assert report['auxiliary_added_frames']==[data['start']+1]
    assert report['timing']['combined_wall_seconds'] is None and report['timing']['combined_processing_fps'] is None
    assert report['timing']['auxiliary_stage_wall_seconds']>=0
    assert 'wall_seconds' not in report and 'processing_fps' not in report
    assert report['baseline_runtime_metadata']['wall_seconds']==42.
    assert {r['role'] for r in report['auxiliary_models']}=={'additional_ball_recovery019','actual_auxiliary_person_context'}
    assert report['baseline_inference_performed'] is False and report['auxiliary_inference_performed'] is True
    assert all(p.read_bytes()==value for p,value in before.items())


def test_legacy_missing_timestamp_adds_only_clock_and_keeps_original_fields(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch,legacy=True);out=tmp_path/'actual'
    report=module.run(data['baseline'],data['checkpoint'],out,detect_people=False)
    with (out/'ball_tracks.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    assert all(rows[0][key]==value for key,value in data['rows'][0].items())
    assert [float(r['time_seconds']) for r in rows]==[0.,.04,.08,.12]
    assert report['source_timestamps_added_for_legacy_csv']
    assert report['auxiliary_person_context']['mode']=='no_person_context_explicit'
    assert data['person'].calls==[]


def test_cached_people_are_source_bound_and_skip_new_person_inference(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);folder=tmp_path/'people';folder.mkdir();tracks=folder/'tracks.csv'
    pd.DataFrame([dict(source_frame=n,x1=2.,y1=3.,x2=6.,y2=7.) for n in range(8)]).to_csv(tracks,index=False)
    (folder/'summary.json').write_text(json.dumps(dict(source=str(data['source']),source_sha256=module.digest(data['source']),source_start_frame=0,processed_frames=8)))
    result=module.run(data['baseline'],data['checkpoint'],tmp_path/'actual',players=tracks)
    assert result['auxiliary_person_context']['mode']=='cached_measured_people'
    assert data['person'].calls==[] and all(r['people']==[[2.,3.,6.,7.]] for r in data['engine'].calls)
    assert len(result['auxiliary_models'])==1


def test_wrong_people_source_hash_rejected_before_inference(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);folder=tmp_path/'people';folder.mkdir();tracks=folder/'tracks.csv';tracks.write_text('source_frame,x1,y1,x2,y2\n')
    (folder/'summary.json').write_text(json.dumps(dict(source=str(data['source']),source_sha256='wrong',source_start_frame=0,processed_frames=8)))
    out=tmp_path/'actual'
    with pytest.raises(ValueError,match='people source hash'):module.run(data['baseline'],data['checkpoint'],out,players=tracks)
    assert not out.exists() and data['engine'].calls==[]


def test_source_replacement_at_same_path_is_rejected(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);data['source'].write_bytes(b'replaced source')
    with pytest.raises(ValueError,match='Source hash mismatch'):module.run(data['baseline'],data['checkpoint'],tmp_path/'actual')
    assert data['engine'].calls==[]


def test_completed019_checkpoint_replacement_is_rejected(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);data['checkpoint'].write_bytes(b'wrong checkpoint')
    with pytest.raises(ValueError,match='completed019 best'):module.run(data['baseline'],data['checkpoint'],tmp_path/'actual')
    assert data['engine'].calls==[]


def test_wrong_source_fps_fails_before_creating_outputs_or_running_models(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch)
    class BadFPS(Capture):fps=24.
    monkeypatch.setattr(module.cv2,'VideoCapture',BadFPS);out=tmp_path/'actual'
    with pytest.raises(ValueError,match='source FPS'):module.run(data['baseline'],data['checkpoint'],out)
    assert not out.exists() and data['engine'].calls==[]


def test_future_or_noncurrent_measurement_cannot_enter_csv(tmp_path,monkeypatch):
    data=fixture(tmp_path,monkeypatch);data['engine'].future=True;out=tmp_path/'actual'
    with pytest.raises(ValueError,match='current measured source record'):module.run(data['baseline'],data['checkpoint'],out)
    assert (out/'experiment.json').exists() and not (out/'ball_tracks.csv').exists()
