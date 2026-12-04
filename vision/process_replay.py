"""Create a dashboard replay from a local video using the reviewed ball model."""
import argparse
import os
import sys
import time
from pathlib import Path

from project_paths import PROJECT_ROOT


def main():
    pipeline_started = time.perf_counter()
    stages = {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fusion-policy', choices=['full','demand'], default=None, help='Recovery scheduling; demand is the default when fusion is enabled')
    parser.add_argument('--no-ball-edge-guard',action='store_true',help='Disable validated horizontal boundary guard in fusion mode')
    patch_options=parser.add_mutually_exclusive_group()
    patch_options.add_argument('--ball-patch-recovery',action='store_true',help='Enable the separately evaluated018 patch experiment')
    patch_options.add_argument('--ball-patch-config',type=Path,help='Use an explicit hash-bound candidate classifier release')
    parser.add_argument('--ball-fusion-model',type=Path,help='Local recovery checkpoint override for an evaluated experiment')
    parser.add_argument('--ball-fusion', action='store_true', help='Use the evaluated expanded model for confirmed recovery')
    parser.add_argument('--ball-auxiliary-model',type=Path,help='Additional local recovery checkpoint for a measured-only experiment')
    parser.add_argument('--ball-profile',choices=['standard','enhanced'],default='standard',help='Enhanced enables validated extra measured recovery for offline review')
    parser.add_argument('--frames', type=int, default=600)
    parser.add_argument('--record-timing', action='store_true', help='Write source-bound model/inference/render stage wall times')
    parser.add_argument('--control-profile', choices=['standard','temporal','guarded'], default='standard', help='Optional measured continuity or guarded measurement rearming')
    parser.add_argument('--no-player-pitch-filter',action='store_true',help='Keep people outside the validated pitch neighborhood')
    parser.add_argument('--no-player-id-stitch',action='store_true',help='Keep native person IDs without causal short-gap stitching')
    parser.add_argument('--no-control-context', action='store_true',
                        help='Skip additional near-ball person detection for control ambiguity')
    parser.add_argument('--no-closeup-recovery', action='store_true',
                        help='Disable large-ball recovery for a baseline comparison')
    parser.add_argument('--ball-model', type=Path, default=PROJECT_ROOT /
                        'outputs/ball_training/pilot_007_medium/training/weights/best.pt')
    args = parser.parse_args()
    if args.ball_profile=='enhanced':
        expected_primary=PROJECT_ROOT/'outputs/ball_training/pilot_007_medium/training/weights/best.pt'
        if (args.ball_patch_recovery or args.ball_patch_config is not None or args.ball_fusion_model is not None
                or args.ball_auxiliary_model is not None or args.no_ball_edge_guard or args.no_closeup_recovery
                or args.fusion_policy not in (None,'demand') or args.ball_model.resolve()!=expected_primary.resolve()):
            parser.error('Enhanced profile cannot be combined with ball model/filter overrides')
        from vision.ball_profiles import load_enhanced
        try:profile=load_enhanced()
        except (OSError,ValueError,KeyError) as error:parser.error(f'Enhanced profile unavailable: {error}')
        args.ball_model=profile['primary'];args.ball_fusion=True;args.ball_fusion_model=profile['fusion']
        args.ball_auxiliary_model=profile['auxiliary'];args.ball_patch_config=profile['patch_config'];args.fusion_policy='demand'
    if args.control_profile != 'standard':
        from vision.control_profiles import control_profile_metadata
        try:control_profile_metadata(25., args.control_profile)  # Availability preflight; actual FPS is resolved from the source.
        except (OSError,ValueError,ImportError) as error:parser.error(f'{args.control_profile.title()} control unavailable: {error}')
    uses_patch=args.ball_patch_recovery or args.ball_patch_config is not None
    if uses_patch and not args.ball_fusion:parser.error('Patch recovery requires --ball-fusion')
    if uses_patch and args.no_ball_edge_guard:parser.error('Patch recovery requires the horizontal edge guard')
    if args.ball_fusion_model is not None and not args.ball_fusion:parser.error('--ball-fusion-model requires --ball-fusion')
    if args.ball_auxiliary_model is not None and (not args.ball_fusion or args.no_ball_edge_guard or not args.ball_auxiliary_model.is_file()):parser.error('--ball-auxiliary-model requires --ball-fusion, edge guard and an existing local checkpoint')
    patch_config=args.ball_patch_config or (PROJECT_ROOT/'outputs/ball_training/patch_018/release.json' if args.ball_patch_recovery else None)
    if patch_config is not None and not patch_config.is_file():parser.error('The evaluated patch recovery configuration is unavailable')
    args.fusion_policy = args.fusion_policy or ('demand' if args.ball_fusion else 'full')
    if args.fusion_policy == 'demand' and not args.ball_fusion:
        parser.error('--fusion-policy demand requires --ball-fusion')
    if args.frames < 1 or not args.video.is_file() or not args.ball_model.is_file():
        parser.error('Provide a local video, ball checkpoint, and positive frame count.')
    if args.output.exists():
        parser.error('Choose a new output directory to preserve earlier replays.')

    stages['preflight'] = time.perf_counter() - pipeline_started
    runtime = PROJECT_ROOT / 'outputs/ball_training/cuda_packages'
    if (runtime / 'torch/__init__.py').is_file() and 'torch' not in sys.modules:
        sys.path.insert(0, str(runtime))
    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

    from vision import team_tracking, track_ball, video_dashboard

    fusion_model = (args.ball_fusion_model or PROJECT_ROOT / 'outputs/ball_training/pilot_010_medium_expanded/training/weights/best.pt') if args.ball_fusion else None
    if fusion_model is not None and not fusion_model.is_file():
        parser.error('The expanded recovery checkpoint is missing.')
    players = args.output / 'players'
    ball = args.output / 'ball'
    stage_started = time.perf_counter()
    team_tracking.run(video=args.video, output=players, max_frames=args.frames,
                      identity_stitch=not args.no_player_id_stitch, pitch_filter=not args.no_player_pitch_filter)
    stages['players'] = time.perf_counter() - stage_started
    import json
    summary = json.loads((players / 'summary.json').read_text(encoding='utf-8'))
    count = summary['processed_frames']
    if count < 1:
        raise ValueError('The player stage decoded no frames.')
    stage_started = time.perf_counter()
    track_ball.run(video=args.video, output=ball, model=args.ball_model, max_frames=count,
                   players_csv=players / 'tracks.csv', search='association_verified',
                   ball_class=0, imgsz=960, recover_closeups=not args.no_closeup_recovery, fusion_model=fusion_model, fusion_policy=args.fusion_policy, quality_recovery=args.ball_fusion and not args.no_ball_edge_guard, quality_mode='edge',patch_config=patch_config,auxiliary_model=args.ball_auxiliary_model)
    stages['ball'] = time.perf_counter() - stage_started
    stages['control_context'] = 0.0
    if not args.no_control_context:
        stage_started = time.perf_counter()
        from vision.control_context import run as refine_control_context
        refine_control_context(players / 'tracks.csv', ball / 'ball_tracks.csv', team_tracking.QUALITY_MODEL)
        stages['control_context'] = time.perf_counter() - stage_started
    control_options = {'control_profile': args.control_profile} if args.control_profile != 'standard' else {}
    stage_started = time.perf_counter()
    video_dashboard.prepare(players / 'tracks.csv', ball / 'ball_tracks.csv', args.output / 'bundle', **control_options)
    stages['bundle'] = time.perf_counter() - stage_started
    if args.record_timing:
        from vision.replay_timing import write_stage_report
        write_stage_report(args.video, args.output, time.perf_counter()-pipeline_started, stages,
                           ball_profile=args.ball_profile, control_profile=args.control_profile)


if __name__ == '__main__':
    main()
