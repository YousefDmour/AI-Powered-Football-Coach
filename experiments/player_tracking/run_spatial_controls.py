"""Two fixed development controls to isolate score fusion and camera compensation."""
from experiments.ball import run_ball_pilot as p
from vision.team_tracking import run

CONFIGS={
 'spatial_only':dict(conf=.1,tracker_type='botsort',tracker_overrides=dict(fuse_score=False)),
 'no_gmc':dict(conf=.1,tracker_type='botsort',tracker_overrides=dict(gmc_method='none')),
}


def main():
    root=p.ROOT/'outputs/vision/player_tracking_015'
    p.write_json(root/'spatial_control_plan.json',dict(configurations=CONFIGS,policy='Development-only tests motivated by score/IoU gating. Preserved experiment hypothesis; later reserved results are recorded separately.'))
    for dataset,video,count in [('provider',p.ROOT/'outputs/vision/provider_validation_187/source.mp4',300),('local',p.ROOT/'outputs/vision/possession_v2/continuous_25fps.mp4',325)]:
     for name,settings in CONFIGS.items():
      dest=root/dataset/name
      if dest.exists():raise FileExistsError(dest)
      run(video=video,output=dest,max_frames=count,**settings)


if __name__=='__main__':main()
