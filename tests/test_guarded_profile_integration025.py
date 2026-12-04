"""Opt-in guarded profile plumbing, source-bound rendering and UI provenance."""
from copy import deepcopy
import hashlib
import csv
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tests.test_control_profile_integration import moving_replay, decode
from vision import control_profiles, process_replay, team_tracking, track_ball, video_dashboard
from vision.control_profiles import create_control, control_profile_metadata, profile_inventory, validate_timeline_profile
from vision.reacquisition_control import ReacquisitionControl


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def retained_gap_replay(tmp_path):
    data=moving_replay(tmp_path)
    # Real aligned media with a close confirmed owner, one missing measurement,
    # then a wider retained-radius baseline output. V3 targets this case only.
    with data['balls'].open(encoding='utf-8',newline='') as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
    for index in range(6):
        rows[index]['x']=str(200.+8*index)
        data['measured'][index]={'x':200.+8*index,'y':300.}
    rows[7]['x']=str(200.+8*7+40.)
    data['measured'][7]={'x':200.+8*7+40.,'y':300.}
    with data['balls'].open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return data


def test_guarded_factory_commits_exact_policy_and_composed_dependencies():
    policy=create_control(25,'guarded');metadata=control_profile_metadata(25,'guarded')
    assert type(policy) is ReacquisitionControl
    assert metadata['name']=='guarded' and metadata['id']=='guarded_reacquisition025'
    assert metadata['parameters']==ReacquisitionControl.profile()
    assert metadata['policy_code_sha256']==digest(inspect.getsourcefile(ReacquisitionControl))
    timeline={'fps':25,'control_profile':metadata}
    assert validate_timeline_profile(json.loads(json.dumps(timeline)))=='guarded'
    inventory=profile_inventory(timeline)
    assert [item['role'] for item in inventory]==[
        'control_policy','baseline_control_policy','control_dependency:continuity_control.py','control_dependency:temporal_control.py']
    assert {Path(item['path']).name for item in inventory}=={
        'reacquisition_control.py','possession.py','continuity_control.py','temporal_control.py'}
    assert all(item['sha256']==digest(item['path']) for item in inventory)


def test_rehashing_altered_guard_dependency_cannot_authorize_a_different_policy():
    metadata=control_profile_metadata(25,'guarded')
    metadata['parameters']['dependency_module_sha256']['vision/continuity_control.py']='0'*64
    metadata['parameters_sha256']=hashlib.sha256(json.dumps(metadata['parameters'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    with pytest.raises(ValueError,match='parameters or code hashes'):
        validate_timeline_profile({'fps':25,'control_profile':metadata})


@pytest.mark.parametrize('selected_profile',[None,'standard','temporal','guarded'])
def test_full_replay_cli_forwards_opt_in_profile_and_preserves_default_call(tmp_path,monkeypatch,selected_profile):
    source,model=tmp_path/'source.mp4',tmp_path/'model.pt'
    source.write_bytes(b'stubbed source');model.write_bytes(b'stubbed checkpoint')
    output=tmp_path/'new';calls=[]
    def people(**kwargs):
        kwargs['output'].mkdir(parents=True)
        (kwargs['output']/'summary.json').write_text(json.dumps({'processed_frames':3}))
        calls.append(('people',kwargs))
    monkeypatch.setattr(team_tracking,'run',people)
    monkeypatch.setattr(track_ball,'run',lambda **kwargs:calls.append(('ball',kwargs)))
    monkeypatch.setattr(video_dashboard,'prepare',lambda *args,**kwargs:calls.append(('bundle',args,kwargs)))
    arguments=['process_replay',str(source),str(output),'--ball-model',str(model),'--frames','3','--no-control-context']
    if selected_profile is not None:arguments+=['--control-profile',selected_profile]
    monkeypatch.setattr(sys,'argv',arguments)
    process_replay.main()
    assert [row[0] for row in calls]==['people','ball','bundle']
    assert calls[-1][1]==(output/'players/tracks.csv',output/'ball/ball_tracks.csv',output/'bundle')
    assert calls[-1][2]==({'control_profile':selected_profile} if selected_profile in ('temporal','guarded') else {})


def test_unavailable_guarded_policy_stops_before_neural_inference_or_outputs(tmp_path,monkeypatch):
    source,model=tmp_path/'source.mp4',tmp_path/'model.pt'
    source.write_bytes(b'source');model.write_bytes(b'checkpoint');output=tmp_path/'uncreated'
    def unavailable(fps,name):
        assert fps==25 and name=='guarded'
        raise ValueError('Synthetic unavailable guarded dependency')
    monkeypatch.setattr(control_profiles,'control_profile_metadata',unavailable)
    monkeypatch.setattr(team_tracking,'run',lambda **kwargs:pytest.fail('Inference started'))
    monkeypatch.setattr(track_ball,'run',lambda **kwargs:pytest.fail('Inference started'))
    monkeypatch.setattr(sys,'argv',['process_replay',str(source),str(output),'--ball-model',str(model),'--control-profile','guarded'])
    with pytest.raises(SystemExit) as error:process_replay.main()
    assert error.value.code==2 and not output.exists()


def test_guarded_cached_cli_renders_current_control_and_removes_postgap_green_overlay(tmp_path):
    data=retained_gap_replay(tmp_path)
    before={p:p.read_bytes() for p in (data['source'],data['players'],data['balls'])}
    standard=video_dashboard.load_timeline(data['players'],data['balls'])
    temporal=video_dashboard.load_timeline(data['players'],data['balls'],control_profile='temporal')
    output=tmp_path/'guarded_bundle'
    result=subprocess.run([sys.executable,'-B','-m','vision.video_dashboard','--players',str(data['players']),
        '--ball',str(data['balls']),'--output',str(output),'--control-profile','guarded'],
        capture_output=True,text=True,encoding='utf-8',check=True)
    assert 'Prepared 12 synchronized frames' in result.stdout
    delivered=json.loads((output/'data.json').read_text(encoding='utf-8'))
    assert delivered['control_profile']==control_profile_metadata(data['fps'],'guarded')
    assert [row['ball'] for row in delivered['frames']]==data['measured']
    assert temporal['frames'][7]['possession']['team']=='team_a'
    blocked=delivered['frames'][7]['possession']
    assert blocked['team']=='unknown' and blocked['track_id'] is None
    assert blocked['reason']=='postgap_ball_separation'
    assert all(delivered['frames'][index]['possession']['team']=='team_a' for index in (2,5))
    overlay=json.loads((output/'overlay.json').read_text(encoding='utf-8'))
    assert overlay['video_sha256']==digest(output/'clip.webm')==delivered['video_overlay']['video_sha256']
    assert overlay['source_sha256']==digest(data['source'])
    for path in ReacquisitionControl.policy_dependencies()+[Path(inspect.getsourcefile(ReacquisitionControl))]:
        assert overlay['input_sha256'][str(path.resolve())]==digest(path)
    fps,images=decode(output/'clip.webm');_,originals=decode(data['source'])
    assert len(images)==data['count'] and fps==pytest.approx(data['fps'])
    for index in (2,5,6,7):
        image=images[index]
        assert abs(image[570:590,650:700].mean()-originals[data['start']+index][570:590,650:700].mean())<10
        left=round(data['geometry'][data['start']+index][0]['x1'])
        edge=image[220:250,left-2:left+3].astype(int)
        green=(edge[:,:,1]>140)&(edge[:,:,1]-edge[:,:,0]>70)&(edge[:,:,1]-edge[:,:,2]>70)
        assert bool(green.any())==(index in (2,5))
    assert before=={p:p.read_bytes() for p in before}
    assert video_dashboard.load_timeline(data['players'],data['balls'])==standard
    assert video_dashboard.load_timeline(data['players'],data['balls'],control_profile='temporal')==temporal


def test_guarded_arabic_reason_and_method_and_prefix_export_keep_profile(tmp_path):
    if shutil.which('node') is None:pytest.skip('Node unavailable')
    data=retained_gap_replay(tmp_path)
    timeline=video_dashboard.load_timeline(data['players'],data['balls'],control_profile='guarded')
    fixture=tmp_path/'ui.json';fixture.write_text(json.dumps(timeline),encoding='utf-8')
    script=r'''
const fs=require('node:fs'),vm=require('node:vm');
const bundle=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const nodes={};let exported;
const get=id=>nodes[id]||={textContent:'',hidden:false,value:0,listeners:{},addEventListener(name,fn){this.listeners[name]=fn;}};
get('vision-video').currentTime=7.01/bundle.fps;get('vision-video').duration=bundle.frames.length/bundle.fps;
const context={document:{getElementById:get,createElement:()=>({click(){}})},window:{location:{hash:''}},console,
setTimeout:fn=>fn(),Blob:class{constructor(parts){this.parts=parts;}},
URL:{createObjectURL(blob){exported=JSON.parse(blob.parts[0]);return 'blob:test';},revokeObjectURL(){}},
fetch:async path=>path.includes('quality')?{ok:false,status:404}:{ok:true,status:200,json:async()=>bundle}};
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),context);
setImmediate(()=>setImmediate(()=>{get('vision-video').listeners.loadedmetadata();get('vision-export').listeners.click();
console.log(JSON.stringify({reason:get('vision-control-reason').textContent,method:get('vision-control-method').textContent,exported}));}));
'''
    asset=Path(__file__).resolve().parents[1]/'live/web/vision.js'
    result=subprocess.run(['node','-e',script,str(asset),str(fixture)],capture_output=True,text=True,encoding='utf-8',check=True)
    displayed=json.loads(result.stdout)
    assert 'ابتعدت الكرة' in displayed['reason'] and 'هندسة الصورة' in displayed['method']
    exported=displayed['exported']
    assert exported['control_profile']==timeline['control_profile']
    assert exported['frames']==timeline['frames'][:8]
    assert exported['through_source_frame']==data['start']+7
    assert not {'quality','review','timing','measurement_coverage'}.intersection(exported)
