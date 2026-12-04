"""Fixed tracker candidates on one provider development clip and local moving clip."""
from experiments.ball import run_ball_pilot as p
from vision.team_tracking import run

CONFIGS={
 'baseline':dict(conf=.2,tracker_type='botsort'),
 'low_band':dict(conf=.1,tracker_type='botsort'),
 'bytetrack':dict(conf=.1,tracker_type='bytetrack'),
 'native_reid':dict(conf=.1,tracker_type='botsort',tracker_overrides=dict(with_reid=True,model='auto',proximity_thresh=.1,appearance_thresh=.8)),
}


def main():
    root=p.ROOT/'outputs/vision/player_tracking_015';root.mkdir(exist_ok=True)
    p.write_json(root/'plan.json',dict(configurations=CONFIGS,development='SNMOT-187',reserved='SNMOT-149',model_sha256=p.digest(p.BASELINE),policy='Fixed configs before ground-truth identity scoring. No weight training. Local trajectories are diagnostic unless manually referenced.'))
    for name,config in CONFIGS.items():
        output=root/'provider'/name
        if output.exists():raise FileExistsError(output)
        run(video=p.ROOT/'outputs/vision/provider_validation_187/source.mp4',output=output,max_frames=300,**config)
    for name,config in CONFIGS.items():
        output=root/'local'/name
        if output.exists():raise FileExistsError(output)
        run(video=p.ROOT/'outputs/vision/possession_v2/continuous_25fps.mp4',output=output,max_frames=325,**config)


if __name__=='__main__':main()
