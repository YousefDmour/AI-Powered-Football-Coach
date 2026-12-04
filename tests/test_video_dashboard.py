import json

import pytest

from vision.video_dashboard import load_timeline


def test_video_counts_and_ball_state_use_the_same_original_frame(tmp_path):
    player_dir, ball_dir = tmp_path / "players", tmp_path / "ball"
    player_dir.mkdir()
    ball_dir.mkdir()
    people = player_dir / "tracks.csv"
    ball = ball_dir / "ball_tracks.csv"
    summary = {"source": str(tmp_path / "source.mp4"), "source_fps": 25,
               "source_start_frame": 50, "processed_frames": 3}
    (player_dir / "summary.json").write_text(json.dumps({**summary, "stride": 1}))
    (ball_dir / "summary.json").write_text(json.dumps({**summary, "cached_players_csv": str(people)}))
    people.write_text(
        "source_frame,time_seconds,track_id,team\n"
        "50,2,0:1,team_a\n50,2,0:1,team_a\n50,2,0:2,official_candidate\n"
        "51,2.04,0:3,team_b\n51,2.04,,team_a\n",
        encoding="utf-8",
    )
    header = "source_frame,time_seconds,state,x,y\n"
    ball.write_text(header + "50,2,pending,,\n51,2.04,observed,10,20\n52,2.08,unknown,,\n", encoding="utf-8")

    timeline = load_timeline(people, ball)
    assert timeline["fps"] == 25
    assert timeline["frames"] == [
        {"source_frame": 50, "team_a": 1, "team_b": 0, "unclassified": 0, "ball": None},
        {"source_frame": 51, "team_a": 0, "team_b": 1, "unclassified": 1, "ball": {"x": 10, "y": 20}},
        {"source_frame": 52, "team_a": 0, "team_b": 0, "unclassified": 0, "ball": None},
    ]

    ball.write_text(header + "50,2,pending,,\n52,2.08,unknown,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="consecutive"):
        load_timeline(people, ball)


def test_control_timeline_is_causal_and_all_frames_have_a_denominator(tmp_path):
    player_dir, ball_dir = tmp_path / 'players', tmp_path / 'ball'
    player_dir.mkdir();ball_dir.mkdir()
    people, ball = player_dir / 'tracks.csv', ball_dir / 'ball_tracks.csv'
    summary = dict(source=str(tmp_path/'source.mp4'), source_fps=25,
                   source_start_frame=10, processed_frames=6, scene_cuts=[15])
    (player_dir/'summary.json').write_text(json.dumps(dict(summary,stride=1)))
    (ball_dir/'summary.json').write_text(json.dumps(dict(summary,cached_players_csv=str(people))))
    people.write_text('source_frame,time_seconds,track_id,team,x1,y1,x2,y2\n' +
                     ''.join(f'{n},{n/25},p,team_a,90,0,110,100\n' for n in range(10,16)))
    ball.write_text('source_frame,time_seconds,state,x,y\n' + ''.join(
        f'{n},{n/25},unknown,,\n' if n==13 else f'{n},{n/25},observed,100,100\n'
        for n in range(10,16)))
    timeline=load_timeline(people,ball)
    frames=timeline['frames']
    assert timeline['possession_method']=='causal_visible_foot_control'
    assert [f['possession']['team'] for f in frames]==[
        'unknown','unknown','team_a','unknown','team_a','unknown']
    for n,frame in enumerate(frames,1):
        p=frame['possession']
        assert sum(p['frames'].values())==n
        assert p['control_coverage']==pytest.approx((p['frames']['team_a']+p['frames']['team_b'])/n)
    assert frames[0]['possession']['share_of_confirmed']['team_a'] is None
    assert frames[3]['possession']['reason']=='ball_missing'
    assert frames[5]['possession']['reason']=='confirming'
