"""Evaluate additional person context on both saved control clips."""
from experiments.ball import run_ball_pilot as pilot
from vision.control_context import run

for name in ('control_final','white_attack_control'):
    root=pilot.ROOT/'outputs/vision/possession_v2'/name
    run(root/'players/tracks.csv',root/'ball/ball_tracks.csv',pilot.BASELINE)
