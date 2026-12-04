"""Validate actual007+010+019CNN+019auxiliary inference on frozen known cases."""
import argparse
import math
from pathlib import Path
import pandas as pd
from experiments.ball import run_ball_pilot as p
from vision.track_ball import run
from experiments.integrated.evaluate_context_019 import compare_case


def batch(plan_file,auxiliary,patch_config,output,cases):
    plan_file,auxiliary,patch_config,output=map(Path,(plan_file,auxiliary,patch_config,output))
    if output.exists():raise FileExistsError('Preserve previous runtime comparison')
    plan=p.read_json(plan_file)
    if len(set(cases))!=len(cases) or any(n not in plan['cases'] for n in cases):raise ValueError('Invalid cases')
    output.mkdir(parents=True);reports={}
    for name in cases:
        case=plan['cases'][name];original=p.read_json(Path(case['summary']));destination=output/name/'ball'
        destination.parent.mkdir()
        run(video=Path(original['source']),output=destination,model=Path(original['model']),
            max_frames=original['processed_frames'],start_frame=original['source_start_frame'],
            players_csv=original.get('cached_players_csv'),search='association_verified',ball_class=0,imgsz=960,
            recover_closeups=True,fusion_model=Path(original['fusion_model']),fusion_policy='demand',
            quality_recovery=True,quality_mode='edge',patch_config=patch_config,auxiliary_model=auxiliary)
        report=compare_case(plan_file,name,destination,mode='additive',output=destination.parent/'comparison.json')
        # The cache composition is an expected result only, never an inference input.
        old=pd.read_csv(case['tracks']);cnn=pd.read_csv(p.ROOT/f'outputs/vision/context_019/active/one_percent/{name}/trial/ball_tracks.csv')
        extra=pd.read_csv(p.ROOT/f'outputs/vision/context_019/scoped_benchmark_002/{name}/ball/ball_tracks.csv')
        actual=pd.read_csv(destination/'ball_tracks.csv');differences=[]
        for a,b,c,d in zip(old.to_dict('records'),cnn.to_dict('records'),extra.to_dict('records'),actual.to_dict('records')):
            expected=a if a['state']=='observed' else b if b['state']=='observed' else c
            wrong_state=(expected['state']=='observed')!=(d['state']=='observed')
            error=math.dist((expected['x'],expected['y']),(d['x'],d['y'])) if expected['state']==d['state']=='observed' else None
            if wrong_state or (error is not None and error>.001):differences.append(dict(source_frame=a['source_frame'],expected=expected['state'],actual=d['state'],center_delta=error))
        equivalence=dict(expected='old007010 > validation-selected019CNN > scoped019measuredrecovery',
            coordinate_tolerance_pixels=.001,differing_frames=differences,matched=not differences,
            baseline_primary_context=original.get('cached_players_csv'),quality_mode_used='edge',
            limits='Actual ball-stage NN inference with cached measured people; excludes person inference/model initialization.')
        p.write_json(destination.parent/'equivalence.json',equivalence)
        reports[name]=dict(correct_gain=report['correct_gain'],passed=report['passed'],new_wrong_frames=report['new_wrong_frames'],
            unscored_additions=report['unscored_addition_frames'],lost_correct=report['lost_baseline_correct_frames'],equivalent=not differences)
        p.write_json(output/'progress.json',dict(cases=reports,production_enabled=False));print('ACTUAL_RUNTIME',name,reports[name],flush=True)
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',dest='plan_file',type=Path,required=True)
    parser.add_argument('--auxiliary',type=Path,required=True);parser.add_argument('--patch-config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--cases',nargs='+',required=True)
    batch(**vars(parser.parse_args()))

if __name__=='__main__':main()
