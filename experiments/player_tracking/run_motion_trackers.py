"""Development-only motion-association alternatives with the original detector cutoff."""
from experiments.ball import run_ball_pilot as p
from vision.team_tracking import run

CONFIGS={
 'ocsort':dict(conf=.2,tracker_type='ocsort'),
 'fasttrack':dict(conf=.2,tracker_type='fasttrack'),
 'tracktrack':dict(conf=.2,tracker_type='tracktrack',tracker_overrides=dict(track_high_thresh=.25,track_low_thresh=.1,new_track_thresh=.25,match_thresh=.8,with_reid=False)),
}


def main():
    root=p.ROOT/'outputs/vision/player_tracking_015'
    p.write_json(root/'motion_tracker_plan.json',dict(configurations=CONFIGS,policy='Fixed additional development hypotheses after low-band failed reserved validation. Original detector cutoff retained; no external weights or ReID. No automatic default promotion.'))
    for name,settings in CONFIGS.items():
     out=root/'provider'/name
     if out.exists():raise FileExistsError(out)
     run(video=p.ROOT/'outputs/vision/provider_validation_187/source.mp4',output=out,max_frames=300,**settings)


if __name__=='__main__':main()
