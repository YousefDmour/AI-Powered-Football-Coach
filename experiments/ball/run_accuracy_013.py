"""Evaluate a fixed edge/airborne rule on the development sequence before holdout."""
from . import run_ball_pilot as p
from vision.track_ball import run
from vision.evaluate_ball import evaluate

root=p.ROOT/'outputs/vision/provider_validation_187';out=p.ROOT/'outputs/vision/accuracy_013/development'
table,meta=run(video=root/'source.mp4',output=out,model=p.WORK/'pilot_007_medium/training/weights/best.pt',max_frames=300,players_csv=root/'current/players/tracks.csv',search='association_verified',ball_class=0,imgsz=960,recover_closeups=True,fusion_model=p.WORK/'pilot_010_medium_expanded/training/weights/best.pt',fusion_policy='demand',quality_recovery=True,quality_mode="full")
score=evaluate(table,p.read_json(root/'labels.json')['frames']);p.write_json(out/'evaluation.json',score);print({k:v for k,v in score.items() if k!='details'},flush=True)
