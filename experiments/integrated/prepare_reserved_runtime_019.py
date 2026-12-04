"""Prepare blind accepted007+010 baseline for the frozen196 window; no scoring."""
from pathlib import Path
import argparse,time
from experiments.ball import run_ball_pilot as p
from vision import team_tracking,track_ball

SOURCE=p.ROOT/'outputs/vision/provider_validation_196/source.mp4'
SOURCE_SHA='b41697c1442e95598cdc572b1afeb14504f051e5e96727f3bc6e3038131fd5a9'
PRIMARY=p.WORK/'pilot_007_medium/training/weights/best.pt'
RECOVERY=p.WORK/'pilot_010_medium_expanded/training/weights/best.pt'
PRIMARY_SHA='c923fb0fa6a21afdc60c878af34302d7eecba17c1c85d5fe437b26d3b7e5e47a'
RECOVERY_SHA='9d93ca3c4491eb252f1deed8d28ee23c98d1ada08f7c9b0f0e601aca51208f60'


def run(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve earlier reserved baseline')
    for path,expected in ((SOURCE,SOURCE_SHA),(PRIMARY,PRIMARY_SHA),(RECOVERY,RECOVERY_SHA)):
        if p.digest(path)!=expected:raise ValueError('Frozen reserved source/model changed')
    output.mkdir(parents=True)
    p.write_json(output/'protocol.json',dict(source=str(SOURCE),source_sha256=SOURCE_SHA,frames=300,
        primary_sha256=PRIMARY_SHA,recovery_sha256=RECOVERY_SHA,
        activity='Blind baseline generation only; no candidate selection or reference labels read',
        exposure='Previouslyscoutedsequence fromknowngame11; notuntouchedmatch',script_sha256=p.digest(Path(__file__))))
    started=time.perf_counter()
    team_tracking.run(video=SOURCE,output=output/'players',max_frames=300,identity_stitch=True,pitch_filter=True)
    metadata=p.read_json(output/'players/summary.json')
    if metadata['processed_frames']!=300:raise ValueError('Incomplete reserved source')
    track_ball.run(video=SOURCE,output=output/'ball',model=PRIMARY,max_frames=300,players_csv=output/'players/tracks.csv',
        search='association_verified',ball_class=0,imgsz=960,recover_closeups=True,fusion_model=RECOVERY,
        fusion_policy='demand',quality_recovery=True,quality_mode='edge')
    p.write_json(output/'complete.json',dict(source_sha256=SOURCE_SHA,frames=300,
        people_sha256=p.digest(output/'players/tracks.csv'),ball_sha256=p.digest(output/'ball/ball_tracks.csv'),
        generation_wall_seconds=time.perf_counter()-started,labels_read=False,scoring_performed=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)

if __name__=='__main__':main()
