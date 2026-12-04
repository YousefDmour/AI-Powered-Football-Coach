"""The role scope excludes all primary reruns, without consulting GT or position."""
import csv
import json

import pandas as pd
import pytest

from experiments.integrated.combine_scoped_019 import combine_scoped, scope_rows
from experiments.integrated.evaluate_context_019 import digest


def test_role_eligibility_is_global_and_independent_of_position():
    baseline=pd.DataFrame([dict(source_frame=n,state='unknown',x=None,y=None) for n in range(5)])
    candidate=pd.DataFrame([dict(source_frame=n,state='observed',x=10+n,y=20,
        origin=origin) for n,origin in enumerate(['primary_model','expanded_recovery','primary_model','scored_ball_recovery_019','other'])])
    result=scope_rows(baseline,candidate)
    assert result['eligible_observed_frames']==[1,3]
    assert result['discarded_primary_frames']==[0,2]
    assert result['discarded_otherwise_addable_primary_frames']==[0,2]
    candidate.loc[0,['x','y']]=[10000,10000]
    assert scope_rows(baseline,candidate)==result


def test_complete_overlay_preserves_original_measurements_and_original_mixed_candidate(tmp_path):
    source=tmp_path/'source.mp4';source.write_bytes(b'source fixture, no inference')
    weights=[]
    for name in ['007','010','019']:
        p=tmp_path/(name+'.pt');p.write_bytes(name.encode());weights.append(p)
    baseline=tmp_path/'baseline';candidate=tmp_path/'candidate';baseline.mkdir();candidate.mkdir()
    header='source_frame,time_seconds,state,x,y,confidence,origin\n'
    (baseline/'ball_tracks.csv').write_text(header+'0,0,observed,10.123456789123456789,10,0.8,primary_model\n1,0.04,unknown,,,,\n2,0.08,unknown,,,,\n3,0.12,unknown,,,,\n')
    (candidate/'ball_tracks.csv').write_text(header+'0,0,observed,999,999,0.9,expanded_recovery\n1,0.04,observed,40,40,0.9,primary_model\n2,0.08,observed,50,50,0.9,expanded_recovery\n3,0.12,observed,60,60,0.9,scored_ball_recovery_019\n')
    shared=dict(source=str(source),source_sha256=digest(source),source_fps=25,source_start_frame=0,processed_frames=4,
        model=str(weights[0]),model_sha256=digest(weights[0]),cached_players_csv=None)
    old=dict(shared,fusion_model=str(weights[1]),fusion_model_sha256=digest(weights[1]),historical_baseline_sha256='a'*64,
        staging_note='Historical internally inferred people; cache field omitted')
    new=dict(shared,fusion_model=str(weights[2]),fusion_model_sha256=digest(weights[2]),wall_seconds=123)
    (baseline/'summary.json').write_text(json.dumps(old));(candidate/'summary.json').write_text(json.dumps(new))
    original={p:p.read_bytes() for folder in [baseline,candidate] for p in folder.iterdir()}
    required={k:old[k] for k in ['model_sha256','fusion_model_sha256']}
    output=tmp_path/'combined'
    result=combine_scoped(baseline,candidate,output,required_models=required)
    after=pd.read_csv(output/'ball_tracks.csv')
    assert after.state.tolist()==['observed','unknown','observed','observed']
    assert result['auxiliary_added_frames']==[2,3]
    assert result['candidate_role_scope']['discarded_otherwise_addable_primary_frames']==[1]
    assert result['candidate_role_scope']['person_context']['legacy_context_mismatch']
    assert result['fusion_model_sha256']==old['fusion_model_sha256']
    with (baseline/'ball_tracks.csv').open(newline='') as stream:before=next(csv.DictReader(stream))
    with (output/'ball_tracks.csv').open(newline='') as stream:written=next(csv.DictReader(stream))
    assert before==written
    assert all(path.read_bytes()==data for path,data in original.items())
    with pytest.raises(FileExistsError):combine_scoped(baseline,candidate,output,required_models=required)
