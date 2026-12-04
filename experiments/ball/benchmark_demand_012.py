"""Compare full and deferred recovery on exact videos and primary player caches."""
from . import run_ball_pilot as p
from vision.track_ball import run
from vision.evaluate_ball import evaluate
import pandas as pd
import numpy as np


def main(output=None):
    out=p.ROOT/'outputs/vision/fusion_demand_012';primary=p.WORK/'pilot_007_medium/training/weights/best.pt';secondary=p.WORK/'pilot_010_medium_expanded/training/weights/best.pt'
    if output is not None:out=p.Path(output)
    if any((out/name).exists() for name in ('local_full','local_demand')):
        raise FileExistsError('Choose a new --output directory to preserve prior benchmarks')
    out.mkdir(parents=True,exist_ok=True)
    source=p.ROOT/'outputs/vision/video_dashboard_minute_001/segment.mp4';players=p.ROOT/'outputs/vision/replay_pipeline_full/players/tracks.csv'
    references=p.read_json(p.WORK/'recovery_007/medium_cached.json')['datasets']['local']['cache'];labels=[r['label'] for r in references if r['label']]
    results={};tables={}
    for policy in ('full','demand'):
        timings=[]
        table,meta=run(video=source,output=out/f'local_{policy}',model=primary,max_frames=600,players_csv=players,search='association_verified',ball_class=0,imgsz=960,recover_closeups=True,fusion_model=secondary,fusion_policy=policy,frame_timings=timings)
        tables[policy]=table
        results[policy]=dict(summary=meta,score=evaluate(table,labels),median_frame_ms=float(np.median(timings[10:])),p95_frame_ms=float(np.percentile(timings[10:],95)))
        p.write_json(out/'local_comparison.json',results)
    a,b=tables['full'],tables['demand'];mask=a.state.eq('observed')
    same=a.state.tolist()==b.state.tolist() and np.allclose(a.loc[mask,['x','y']],b.loc[mask,['x','y']],atol=.0001)
    results['outputs_identical']=bool(same)
    results['inference_frames_saved']=results['full']['summary']['fusion_inference_frames']-results['demand']['summary']['fusion_inference_frames']
    results['speed_ratio']=results['demand']['summary']['processing_fps']/results['full']['summary']['processing_fps']
    p.write_json(out/'local_comparison.json',results)
    print('comparison',same,'inferences saved',results['inference_frames_saved'],'speed ratio',results['speed_ratio'],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=p.Path)
    main(parser.parse_args().output)
