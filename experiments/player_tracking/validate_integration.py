"""Validate actual detector integration against frozen person tracking baselines."""
from pathlib import Path
import pandas as pd
from experiments.ball import run_ball_pilot as p
from experiments.player_tracking.score_candidates import references
from vision.team_tracking import run
from vision.player_tracking_metrics import evaluate
from vision.evaluate_tracking import evaluate as sparse_evaluate

ROOT=p.ROOT/'outputs/vision/player_tracking_015'

def main():
    report={}
    p.cv2.setNumThreads(2)
    for case in ['provider','reserved','fresh','manual','local']:
        base=ROOT/case/'baseline';out=ROOT/case/'integrated';summary=p.read_json(base/'summary.json')
        if out.exists():raise FileExistsError(out)
        original=pd.read_csv(base/'tracks.csv')
        if p.digest(Path(summary['source']))!=summary['source_sha256']:raise ValueError('Source changed')
        new,metadata=run(video=summary['source'],output=out,max_frames=summary['processed_frames'],start_frame=summary['source_start_frame'],identity_stitch=True,pitch_filter=True)
        excluded=pd.read_csv(out/'excluded_people.csv');all_rows=pd.concat([new,excluded],ignore_index=True)
        fields=['source_frame','detector_id','x1','y1','x2','y2','detection_confidence','raw_team','shirt_support']
        left=original[fields].sort_values(['source_frame','detector_id']).reset_index(drop=True)
        right=all_rows[fields].sort_values(['source_frame','detector_id']).reset_index(drop=True)
        pd.testing.assert_frame_equal(left,right,check_dtype=False,check_exact=False,rtol=1e-7,atol=1e-8)
        entry=dict(source_sha256=metadata['source_sha256'],baseline_tracks_sha256=p.digest(base/'tracks.csv'),integrated_tracks_sha256=p.digest(out/'tracks.csv'),source_detection_values_reproduced=True,excluded_detections=len(excluded),identity_algorithm_summary=metadata['identity_algorithm_summary'],processing_fps=metadata['processing_fps'])
        if case in ['provider','reserved','fresh']:
            labels,meta=references({'provider':187,'reserved':149,'fresh':116}[case])
            entry.update(sequence=meta['sequence'],game_id=meta['game_id'],provider_gt_sha256=meta['provider_gt_sha256'],gameinfo_sha256=meta['gameinfo_sha256'])
            for name,df in [('baseline',original),('integrated',new)]:entry[name]=evaluate(df,labels,evaluated_frames=range(metadata['processed_frames']),scene_cuts=metadata['scene_cuts'])
            a,b=entry['baseline'],entry['integrated']
            entry['passed']=b['matched_boxes']==a['matched_boxes'] and b['unmatched_predictions']<=a['unmatched_predictions'] and b['id_switches']<=a['id_switches'] and b['fragments']<=a['fragments'] and b['identity_purity']>=a['identity_purity'] and b['identity_collisions']<=a['identity_collisions']
        elif case=='manual':
            labels=p.read_json(p.ROOT/'data/annotations/heldout_players_300_539.json')['frames']
            for name,df in [('baseline',original),('integrated',new)]:entry[name]=sparse_evaluate(df,labels)
            a,b=entry['baseline'],entry['integrated'];entry['passed']=b['matched_boxes']>=a['matched_boxes'] and b['correct_kit_labels']>=a['correct_kit_labels'] and b['observed_player_id_changes']<=a['observed_player_id_changes']
        else:
            entry['passed']=True;entry['limits']='No dense identity references: diagnostics and geometry parity only.'
        report[case]=entry;p.write_json(ROOT/'integration_scores.json',report)
        keys=['matched_boxes','unmatched_predictions','id_switches','fragments','identity_purity','correct_kit_labels','observed_player_id_changes']
        print(case,{name:{k:entry[name][k] for k in keys if k in entry[name]} for name in ['baseline','integrated'] if name in entry},'passed',entry['passed'],flush=True)
    if not all(row['passed'] for row in report.values()):raise RuntimeError('Integrated person tracking regressed')
    return report

if __name__=='__main__':main()
