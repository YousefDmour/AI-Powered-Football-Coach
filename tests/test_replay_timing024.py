from pathlib import Path
import json,hashlib
import pytest
from vision.replay_timing import stage_report,write_stage_report


def inputs(tmp_path):
    source=tmp_path/'source.bin';source.write_bytes(b'fixed original bytes')
    output=tmp_path/'run';(output/'players').mkdir(parents=True);(output/'bundle').mkdir()
    sha=hashlib.sha256(source.read_bytes()).hexdigest()
    people={'source':str(source),'source_sha256':sha,'source_fps':25.,'source_start_frame':0,'processed_frames':3}
    timeline={'source_sha256':sha,'fps':25.,'frames':[{'source_frame':n} for n in range(3)]}
    (output/'players/summary.json').write_text(json.dumps(people));(output/'bundle/data.json').write_text(json.dumps(timeline))
    return source,output


def test_stage_report_binds_completed_frame_window_and_preserves_source_inputs(tmp_path):
    source,output=inputs(tmp_path);before=source.read_bytes()
    result=write_stage_report(source,output,5.,{'preflight':.5,'players':1.,'ball':2.,'control_context':.25,'bundle':.5},ball_profile='enhanced',control_profile='temporal')
    assert result['source_sha256']==hashlib.sha256(before).hexdigest()
    assert result['timeline_sha256']==hashlib.sha256((output/'bundle/data.json').read_bytes()).hexdigest()
    assert result['processed_frames']==3 and result['clip_duration_seconds']==.12
    assert result['pipeline_wall_seconds']==5 and result['download_and_manual_review_included'] is False
    assert result['profiles']=={'ball':'enhanced','control':'temporal'} and source.read_bytes()==before
    saved=(output/'timing_internal.json').read_bytes()
    with pytest.raises(FileExistsError):write_stage_report(source,output,5.,{'players':1},ball_profile='enhanced',control_profile='temporal')
    assert (output/'timing_internal.json').read_bytes()==saved


@pytest.mark.parametrize('wall,stages',[(0,{'players':0}),(-1,{'players':0}),(float('nan'),{'players':1}),(True,{'players':1}),(1,{}),(1,{'players':2}),(1,{'players':-1}),(1,{'players':True}),(1,{'players':float('inf')})])
def test_invalid_or_overlapping_wall_clock_evidence_cannot_be_published(tmp_path,wall,stages):
    source,output=inputs(tmp_path)
    with pytest.raises(ValueError):write_stage_report(source,output,wall,stages,ball_profile='enhanced',control_profile='temporal')
    assert not (output/'timing_internal.json').exists()


def test_changed_source_or_wrong_timeline_cannot_borrow_processing_time(tmp_path):
    source,output=inputs(tmp_path);source.write_bytes(b'different bytes')
    with pytest.raises(ValueError,match='source/window'):stage_report(source,output,1.,{'players':.2},ball_profile='enhanced',control_profile='temporal')
    source.write_bytes(b'fixed original bytes');p=output/'bundle/data.json';data=json.loads(p.read_text());data['frames'][1]['source_frame']=99;p.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='source/window'):stage_report(source,output,1.,{'players':.2},ball_profile='enhanced',control_profile='temporal')
