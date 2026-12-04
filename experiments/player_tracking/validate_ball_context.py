"""Paired actual fused-ball inference before/after player-stage improvements."""
import pandas as pd
from experiments.ball import run_ball_pilot as p
from vision.track_ball import run
from vision.evaluate_ball import evaluate
ROOT=p.ROOT/'outputs/vision/player_tracking_015'

def main():
    person_report=p.read_json(ROOT/'integration_scores.json')
    if set(person_report)!=set(['provider','reserved','fresh','manual','local']) or not all(r['passed'] for r in person_report.values()):raise ValueError('Person integration must pass first')
    result={};p.cv2.setNumThreads(2)
    for case in ['provider','reserved','fresh','local']:
        records={}
        for mode in ['baseline','integrated']:
            people=ROOT/case/mode;meta=p.read_json(people/'summary.json');out=ROOT/case/(mode+'_ball')
            if out.exists():raise FileExistsError(out)
            table,summary=run(video=meta['source'],output=out,model=p.WORK/'pilot_007_medium/training/weights/best.pt',max_frames=meta['processed_frames'],start_frame=meta['source_start_frame'],players_csv=people/'tracks.csv',search='association_verified',ball_class=0,imgsz=960,recover_closeups=True,fusion_model=p.WORK/'pilot_010_medium_expanded/training/weights/best.pt',fusion_policy='demand',quality_recovery=True,quality_mode='edge')
            records[mode]=table
        fields=['source_frame','state','x','y']
        equal=records['baseline'][fields].equals(records['integrated'][fields])
        entry=dict(source_sha256=summary['source_sha256'],positions_and_states_identical=equal,processed_frames=summary['processed_frames'],model_sha256=summary['model_sha256'],fusion_model_sha256=summary['fusion_model_sha256'])
        if case!='local':
            seq={'provider':187,'reserved':149,'fresh':116}[case];label_file=p.ROOT/f'outputs/vision/provider_validation_{seq}/labels.json';labels=p.read_json(label_file)
            if labels['source_sha256']!=summary['source_sha256']:raise ValueError('Ball source label mismatch')
            entry['annotations_sha256']=p.digest(label_file)
            for mode in ['baseline','integrated']:entry[mode]=evaluate(records[mode],labels['frames'])
            a,b=entry['baseline'],entry['integrated']
            entry['passed']=b['correct_centers']>=a['correct_centers'] and b['wrong_centers_on_visible_frames']<=a['wrong_centers_on_visible_frames'] and b['false_visible_on_not_visible_frames']<=a['false_visible_on_not_visible_frames']
        else:entry['passed']=equal
        result[case]=entry;p.write_json(ROOT/'ball_regression.json',result)
        print(case,'position_equivalence',equal,'passed',entry['passed'],flush=True)
    if not all(r['passed'] for r in result.values()):raise RuntimeError('Ball regression failed')
    return result

if __name__=='__main__':main()
