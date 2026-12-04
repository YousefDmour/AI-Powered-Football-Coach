"""Run source-bound019 comparisons after GPU training/mining completes."""
import argparse
from pathlib import Path
from experiments.ball import run_ball_pilot as p
from experiments.integrated.run_context_019 import detector
from experiments.integrated.evaluate_context_019 import compare_case
from experiments.integrated.combine_recovery_019 import combine


def batch(plan_file,checkpoint,output,cases):
    plan_file,checkpoint,output=map(Path,(plan_file,checkpoint,output))
    if output.exists():raise FileExistsError('Use a fresh batch destination; partial runs remain preserved')
    plan=p.read_json(plan_file)
    if len(set(cases))!=len(cases) or any(n not in plan['cases'] for n in cases):raise ValueError('Unknown/duplicate cases')
    result=p.read_json(checkpoint.parents[2]/'trained_checkpoint.json')
    if p.digest(checkpoint)!=result['sha256']:raise ValueError('019checkpoint changed')
    output.mkdir(parents=True);results={}
    for name in cases:
        case=plan['cases'][name];baseline=Path(case['tracks']).parent
        target=output/name/'replacement';target.parent.mkdir()
        detector(baseline,checkpoint,target)
        replacement=compare_case(plan_file,name,target,mode='replacement',output=target.parent/'replacement_report.json')
        combined=output/name/'auxiliary';combine(baseline,target,combined)
        auxiliary=compare_case(plan_file,name,combined,mode='additive',output=target.parent/'auxiliary_report.json')
        results[name]={kind:{k:report[k] for k in ('correct_gain','passed_scored_gates','pending_visual_review','passed','new_wrong_frames','lost_baseline_correct_frames','unscored_addition_frames')} for kind,report in [('replacement',replacement),('auxiliary',auxiliary)]}
        p.write_json(output/'progress.json',dict(checkpoint_sha256=result['sha256'],plan_sha256=p.digest(plan_file),cases=results,production_enabled=False))
        print('CASE_RESULT',name,results[name],flush=True)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',dest='plan_file',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',required=True);args=parser.parse_args();batch(**vars(args))

if __name__=='__main__':main()
