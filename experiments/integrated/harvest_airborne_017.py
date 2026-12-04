"""Cache measured non-green-context proposals from both active ball checkpoints."""
import argparse
from pathlib import Path
import time
import pandas as pd
from experiments.ball import run_ball_pilot as p
from vision.airborne_recovery import small_white_ball
from vision.ball_tracking import valid_ball


def harvest(ball_dir, output, no_person_inference=False):
    ball_dir,output=Path(ball_dir).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Existing measurements preserved')
    summary=p.read_json(ball_dir/'summary.json');source=Path(summary['source'])
    if p.digest(source)!=summary['source_sha256']:raise ValueError('Source changed')
    paths=[Path(summary['model']),Path(summary['fusion_model'])]
    if [p.digest(x) for x in paths]!=[summary['model_sha256'],summary['fusion_model_sha256']]:raise ValueError('Ball checkpoints changed')
    models=[p.YOLO(str(x)) for x in paths]
    groups={};people_hashes={};person_model=None
    if summary.get('cached_players_csv'):
        players=Path(summary['cached_players_csv']);tables=[pd.read_csv(players)];people_hashes[str(players)]=p.digest(players)
        excluded=players.with_name('excluded_people.csv')
        if excluded.exists():tables.append(pd.read_csv(excluded));people_hashes[str(excluded)]=p.digest(excluded)
        people=pd.concat(tables,ignore_index=True)
        groups={int(n):g[['x1','y1','x2','y2']].values.tolist() for n,g in people.groupby('source_frame')}
    elif not no_person_inference:person_model=p.YOLO(str(p.BASELINE))
    start=summary['source_start_frame'];count=summary['processed_frames'];cuts=set(summary.get('scene_cuts',[]));cap=p.cv2.VideoCapture(str(source));cap.set(p.cv2.CAP_PROP_POS_FRAMES,start)
    records=[];clock=time.perf_counter();p.cv2.setNumThreads(2)
    try:
        for n in range(start,start+count):
            ok,image=cap.read()
            if not ok:raise ValueError('Source ended during harvest')
            people=groups.get(n,[]) if person_model is None else person_model.predict(image,classes=[0],conf=.2,imgsz=1280,device=0,verbose=False)[0].boxes.xyxy.tolist()
            streams=[]
            for detector in models:
                candidates=[]
                for size in [960,1280]:
                    result=detector.predict(image,classes=[0],conf=.05,imgsz=size,device=0,verbose=False)[0]
                    for box,confidence in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist()):
                        if small_white_ball(image,box) and not valid_ball(image,box):candidates.append(dict(bbox=box,confidence=confidence,imgsz=size))
                streams.append(candidates)
            records.append(dict(source_frame=n,first=streams[0],second=streams[1],people=people,cut=n in cuts))
            if (n-start+1)%150==0:print('harvest',n-start+1,'/',count,flush=True)
    finally:cap.release()
    result=dict(source=str(source),source_sha256=summary['source_sha256'],source_fps=summary['source_fps'],source_start_frame=start,processed_frames=count,baseline_tracks=str(ball_dir/'ball_tracks.csv'),baseline_tracks_sha256=p.digest(ball_dir/'ball_tracks.csv'),people_sha256=people_hashes,model_sha256=[p.digest(x) for x in paths],scales=[960,1280],confidence_floor=.05,prefilter='Current raw measured box passes small_white_ball and fails valid_ball. No reference labels or coordinates used.',harvester_sha256=p.digest(Path(__file__)),wall_seconds=time.perf_counter()-clock,records=records)
    output.parent.mkdir(parents=True,exist_ok=True);p.write_json(output,result);print('cache ready',output,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--ball-dir',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--no-person-inference',action='store_true');args=parser.parse_args();harvest(args.ball_dir,args.output,args.no_person_inference)

if __name__=='__main__':main()
