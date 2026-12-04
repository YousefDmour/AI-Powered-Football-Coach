"""Evaluate conservative native-ID stitching using previously measured flow links."""
import argparse
from pathlib import Path
import pandas as pd
from experiments.ball import run_ball_pilot as p
from experiments.player_tracking.benchmark_flow import ROOT
from experiments.player_tracking.score_candidates import references
from vision.player_tracking_metrics import evaluate
from vision.evaluate_tracking import evaluate as sparse_evaluate
from vision.team_colors import StableTeamSmoother
from vision.track_players import summarize


def benchmark(case, fresh_sequence=116):
    from vision.player_identity_stitch import NativeFlowStitcher
    baseline_dir=ROOT/case/'baseline';flow_dir=ROOT/case/'flow';out=ROOT/case/'stitch'
    baseline=pd.read_csv(baseline_dir/'tracks.csv');flow=pd.read_csv(flow_dir/'tracks.csv')
    summary=p.read_json(baseline_dir/'summary.json');flow_summary=p.read_json(flow_dir/'summary.json')
    if p.digest(baseline_dir/'tracks.csv')!=flow_summary['native_tracks_sha256']:
        raise ValueError('Flow links do not belong to this baseline')
    if p.digest(p.ROOT/'vision/player_flow.py')!=flow_summary['flow_module_sha256']:
        raise ValueError('Flow algorithm changed since saved links')
    if p.digest(Path(summary['source']))!=summary['source_sha256']:
        raise ValueError('Source changed')
    fixed=[c for c in baseline.columns if c not in {'track_id','team'}]
    pd.testing.assert_frame_equal(baseline[fixed],flow[fixed],check_exact=True,check_dtype=False)
    if len(baseline)!=len(flow):raise ValueError('Flow detection count changed')
    native_groups={int(f):g.to_dict('records') for f,g in baseline.groupby('source_frame',sort=False)}
    flow_groups={int(f):g.to_dict('records') for f,g in flow.groupby('source_frame',sort=False)}
    tracker=NativeFlowStitcher();smoother=StableTeamSmoother(summary['source_fps'])
    cuts=set(summary['scene_cuts']);rows=[]
    start=summary['source_start_frame'];count=summary['processed_frames']
    for frame in range(start,start+count):
        changed=tracker.update_rows(frame,native_groups.get(frame,[]),flow_groups.get(frame,[]),cut=frame in cuts)
        if frame in cuts:smoother.reset()
        for before,after in zip(native_groups.get(frame,[]),changed):
            row=dict(after);row['native_track_id']=before['track_id']
            row['team']=smoother.update(row['track_id'],row['raw_team'],frame) if pd.notna(row['track_id']) else 'unknown'
            rows.append(row)
    stitched=pd.DataFrame(rows,columns=[*baseline.columns,'native_track_id'])
    pd.testing.assert_frame_equal(baseline[fixed],stitched[fixed],check_exact=True,check_dtype=False)
    if stitched.dropna(subset=['track_id']).duplicated(['source_frame','track_id']).any():
        raise AssertionError('Duplicate canonical identities')
    diag=stitched.dropna(subset=['track_id']).rename(columns={'source_frame':'frame'}).copy();diag['frame']-=start
    stitched_summary=dict(summary,**summarize(diag,count))
    stitched_summary.update(identity_method='native_flow_stitch',identity_stitch_events=tracker.stitch_events,identity_stitch_splits=tracker.splits,source_tracks_sha256=p.digest(baseline_dir/'tracks.csv'),flow_tracks_sha256=p.digest(flow_dir/'tracks.csv'),flow_module_sha256=flow_summary['flow_module_sha256'],stitch_module_sha256=p.digest(p.ROOT/'vision/player_identity_stitch.py'),measured_box_values_and_order_unchanged=True,team_assigned_detections=int(stitched.team.isin(['team_a','team_b']).sum()),label_counts=stitched.team.value_counts().to_dict())
    out.mkdir(exist_ok=True)
    stitched.to_csv(out/'tracks.csv',index=False);p.write_json(out/'summary.json',stitched_summary)
    report=dict(case=case,stitch_events=tracker.stitch_events,stitch_splits=tracker.splits,source_sha256=summary['source_sha256'],source_tracks_sha256=stitched_summary['source_tracks_sha256'],flow_module_sha256=stitched_summary['flow_module_sha256'],stitch_module_sha256=stitched_summary['stitch_module_sha256'],measured_box_values_and_order_unchanged=True,limits='Short-clip causal identity diagnostic. Not official MOT scoring or named-player recognition. No ground truth used for runtime stitching.')
    if case in ['provider','reserved','fresh']:
        labels,meta=references({'provider':187,'reserved':149,'fresh':fresh_sequence}[case])
        if summary['source_sha256']!=meta['source_sha256'] or start!=0 or count!=len(meta['frames']):raise ValueError('Provider source mismatch')
        report.update(sequence=meta['sequence'],game_id=meta['game_id'],provider_gt_sha256=meta['provider_gt_sha256'],gameinfo_sha256=meta['gameinfo_sha256'])
        for name,df in [('baseline',baseline),('stitch',stitched)]:report[name]=evaluate(df,labels,evaluated_frames=range(start,start+count),scene_cuts=cuts)
        for key in ['matched_boxes','missed_boxes','unmatched_predictions','detection_recall','detection_precision']:
            if report['baseline'][key]!=report['stitch'][key]:raise AssertionError('Detection metrics changed')
    elif case=='manual':
        annotation=p.ROOT/'data/annotations/heldout_players_300_539.json'
        labels=p.read_json(annotation)['frames'];report['annotation_sha256']=p.digest(annotation)
        frozen=p.read_json(p.ROOT/'data/validation/heldout_300_539.json')
        if summary['source_sha256']!=frozen['sha256']['data/videos/sample.mp4']:raise ValueError('Manual source mismatch')
        for name,df in [('baseline',baseline),('stitch',stitched)]:report[name]=sparse_evaluate(df,labels)
        report['limits']+=' Sparse partial assistant-reviewed labels only; unlabelled detections are not false positives.'
    else:
        keys=['unique_ids','median_len','det_per_frame']
        report['baseline']={k:summary[k] for k in keys};report['stitch']={k:stitched_summary[k] for k in keys}
        report['limits']+=' No dense identity references for local clip; ID counts alone do not prove accuracy.'
    p.write_json(ROOT/case/'stitch_scores.json',report)
    keys=['id_switches','fragments','identity_purity','identity_collisions','correct_kit_labels','observed_player_id_changes','unique_ids']
    for name in ['baseline','stitch']:print(case,name,{k:report[name][k] for k in keys if k in report[name]},flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--case',choices=['provider','reserved','manual','fresh','local'],required=True);parser.add_argument('--fresh-sequence',type=int,default=116)
    args=parser.parse_args();benchmark(args.case,args.fresh_sequence)


if __name__=='__main__':main()
