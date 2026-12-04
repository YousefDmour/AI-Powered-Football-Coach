"""Run frozen019 detector as recovery; retain raw proposals for context auditing."""
import argparse
from pathlib import Path
import time
from experiments.ball import run_ball_pilot as p
from vision.track_ball import run

PRIMARY_SHA='c923fb0fa6a21afdc60c878af34302d7eecba17c1c85d5fe437b26d3b7e5e47a'
OLD_FUSION_SHA='9d93ca3c4491eb252f1deed8d28ee23c98d1ada08f7c9b0f0e601aca51208f60'


def detector(baseline,checkpoint,output):
    baseline,checkpoint,output=map(Path,(baseline,checkpoint,output))
    if output.exists():raise FileExistsError('Preserve previous019run')
    original=p.read_json(baseline/'summary.json')
    source=Path(original['source']);primary=Path(original['model'])
    if p.digest(source)!=original['source_sha256']:raise ValueError('Source changed')
    if p.digest(primary)!=PRIMARY_SHA or original['model_sha256']!=PRIMARY_SHA:raise ValueError('Unapproved primary')
    # Historical hard fixtures may omit the fusion digest; checkpoint is still pinned.
    if original.get('fusion_model_sha256',OLD_FUSION_SHA)!=OLD_FUSION_SHA:raise ValueError('Not007/010baseline')
    result=p.read_json(checkpoint.parents[2]/'trained_checkpoint.json')
    if p.digest(checkpoint)!=result['sha256']:raise ValueError('Detector019checkpoint changed')
    raw=[];clock=time.perf_counter()
    table,summary=run(video=source,output=output,model=primary,
        max_frames=original['processed_frames'],start_frame=original['source_start_frame'],
        players_csv=original.get('cached_players_csv'),search='association_verified',ball_class=0,imgsz=960,
        recover_closeups=True,fusion_model=checkpoint,fusion_policy='demand',quality_recovery=True,quality_mode='edge',
        raw_measurements=raw)
    by_frame={}
    for row in raw:by_frame[row['source_frame']]=row
    cache=dict(source=str(source.resolve()),source_sha256=summary['source_sha256'],
        source_start_frame=summary['source_start_frame'],processed_frames=summary['processed_frames'],
        source_fps=summary['source_fps'],baseline_tracks=str((output/'ball_tracks.csv').resolve()),
        baseline_tracks_sha256=p.digest(output/'ball_tracks.csv'),model_sha256=summary['fusion_model_sha256'],
        scales=[960,1280],confidence_floor=.05,scene_cuts=summary['scene_cuts'],
        inference_scope='Demand-driven recovery with six-frame history; missing raw records only where primary already observed.',
        records=[by_frame[n] for n in sorted(by_frame)])
    p.write_json(output/'raw_context.json',cache)
    p.write_json(output/'run_provenance.json',dict(baseline=str(baseline.resolve()),
        baseline_summary_sha256=p.digest(baseline/'summary.json'),baseline_tracks_sha256=p.digest(baseline/'ball_tracks.csv'),
        detector_result_sha256=p.digest(checkpoint.parents[2]/'trained_checkpoint.json'),script_sha256=p.digest(Path(__file__)),
        raw_record_count=len(raw),distinct_raw_frames=len(by_frame),wall_seconds=time.perf_counter()-clock,
        limits='Research candidate; keeps007 primary. Replaces010 recovery only. No automatic promotion.'))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    detector(args.baseline,args.checkpoint,args.output)

if __name__=='__main__':main()
