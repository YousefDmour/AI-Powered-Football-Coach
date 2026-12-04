"""Apply a frozen guarded recovery only to missing baseline observations."""
from pathlib import Path
import argparse
from collections import Counter
import math
import pandas as pd
from experiments.ball import run_ball_pilot as p
from experiments.integrated.scored_ball_recovery_018 import ScoredBallRecovery,POLICY
from vision.evaluate_ball import evaluate


def run(cache_file, annotations, output, variant="strict"):
    cache_file,annotations,output=map(Path,(cache_file,annotations,output))
    if output.exists():raise FileExistsError('Preserve previous recovery trial')
    cache=p.read_json(cache_file);source=Path(cache['source']);base_file=Path(cache['baseline_tracks'])
    if p.digest(source)!=cache['source_sha256'] or p.digest(base_file)!=cache['baseline_tracks_sha256']:raise ValueError('Recovery input provenance changed')
    for filename,expected in cache['people_sha256'].items():
        if p.digest(Path(filename))!=expected:raise ValueError('People cache changed')
    labels=p.read_json(annotations)
    if labels.get('source_sha256',cache['source_sha256'])!=cache['source_sha256']:raise ValueError('Reference source differs')
    frames=labels['frames'];start=cache['source_start_frame'];count=cache['processed_frames'];numbers=list(range(start,start+count))
    baseline=pd.read_csv(base_file)
    if baseline.source_frame.tolist()!=numbers or [r['source_frame'] for r in cache['records']]!=numbers:raise ValueError('Unaligned frame timeline')
    calibrated=p.read_json(p.WORK/'patch_018/training/calibration_variants.json')
    if cache['patch_checkpoint_sha256']!=calibrated['checkpoint_sha256']:raise ValueError('Scored checkpoint mismatch')
    threshold=calibrated['variants'][variant]['threshold']
    tracker=ScoredBallRecovery(threshold);rows=[];diagnostics=[]
    if True:
        for before,record in zip(baseline.to_dict('records'),cache['records']):
            result=tracker.update(record['source_frame'],record['first'],record['second'],cut=record['cut'])
            row=dict(before);added=before['state']!='observed' and result['state']=='observed'
            if added:row.update(state='observed',x=result['x'],y=result['y'],confidence=result['confidence'],origin=result['origin'],model_disagreement=False,candidate_count=max(2,int(before.get('candidate_count',0))))
            rows.append(row);diagnostics.append(dict(source_frame=record['source_frame'],baseline_state=before['state'],added=added,**tracker.last))
    trial=pd.DataFrame(rows,columns=baseline.columns)
    selected=baseline.state.eq('observed')
    pd.testing.assert_frame_equal(baseline.loc[selected].reset_index(drop=True),trial.loc[selected].reset_index(drop=True),check_dtype=False,check_exact=True)
    scores={name:evaluate(table,frames) for name,table in [('baseline',baseline),('trial',trial)]}
    a,b=scores['baseline'],scores['trial'];gain=b['correct_centers']-a['correct_centers'];safe=b['wrong_centers_on_visible_frames']<=a['wrong_centers_on_visible_frames'] and b['false_visible_on_not_visible_frames']<=a['false_visible_on_not_visible_frames']
    report=dict(source_sha256=cache['source_sha256'],cache_sha256=p.digest(cache_file),baseline_tracks_sha256=p.digest(base_file),annotations_sha256=p.digest(annotations),module_sha256=p.digest(p.ROOT/'experiments/integrated/scored_ball_recovery_018.py'),policy=POLICY,variant=variant,appearance_threshold=threshold,calibration_sha256=p.digest(p.WORK/"patch_018/training/calibration_variants.json"),scores=scores,added_frames=[r['source_frame'] for r in diagnostics if r['added']],gate_reasons=dict(Counter(r['reason'] for r in diagnostics)),correct_gain=gain,no_scored_error_increase=safe,development_gate_passed=gain>0 and safe,baseline_observed_outputs_unchanged=True,limits='Exploratory development inference on current measured proposals; no GT positions enter recovery. Agreement between correlated checkpoints is not independent evidence. No production adoption without reserved/negative regression.')
    output.mkdir(parents=True);trial.to_csv(output/'trial.csv',index=False);p.write_json(output/'report.json',report);p.write_json(output/'diagnostics.json',diagnostics)
    print(dict(correct_gain=gain,added=len(report['added_frames']),safe=safe,development_gate_passed=report['development_gate_passed'],reasons=report['gate_reasons']),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cache',type=Path,required=True);parser.add_argument('--annotations',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--variant',choices=['strict','component_fp_one_percent'],default='strict');args=parser.parse_args();run(args.cache,args.annotations,args.output,args.variant)

if __name__=='__main__':main()
