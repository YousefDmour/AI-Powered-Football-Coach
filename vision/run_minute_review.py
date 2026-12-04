"""Build and benchmark a fixed 60-second team-count video dashboard."""
import argparse

import cv2

from experiments.ball import run_ball_pilot as pilot
from experiments.ball.run_targeted_004 import checkpoint_configs
from project_paths import PROJECT_ROOT, VISION_OUTPUT_DIR
from vision import team_tracking, track_ball, video_dashboard

ROOT = VISION_OUTPUT_DIR / "video_dashboard_minute_001"
SOURCE = PROJECT_ROOT / "data/videos/match.mp4"
START_SECONDS = 14
DURATION = 60
ANALYSIS_FPS = 10
SAMPLES = tuple(range(25, 600, 50))


def stage_video(segment):
    cap = cv2.VideoCapture(str(SOURCE))
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps != 50:
            raise ValueError("Expected the local 50 FPS highlight video")
        step = int(fps // ANALYSIS_FPS)
        if step * ANALYSIS_FPS != fps:
            raise ValueError("The source rate must be evenly divisible")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(segment), cv2.VideoWriter_fourcc(*"mp4v"), ANALYSIS_FPS, (width, height),
        )
        if not writer.isOpened():
            raise OSError("Could not create the minute-long clip")
        # Sequential reads avoid seeking across corrupt source GOPs.
        for _ in range(int(START_SECONDS * fps)):
            if not cap.grab():
                raise ValueError("Source ended before the window")
        for index in range(int(DURATION * fps)):
            if not cap.grab():
                raise ValueError("Source ended inside the window")
            if index % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("Could not retrieve sampled frame")
                writer.write(frame)
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def stage_samples(segment):
    folder = ROOT / "reference_frames"
    folder.mkdir()
    cap = cv2.VideoCapture(str(segment))
    samples = []
    try:
        for frame_number in range(DURATION * ANALYSIS_FPS):
            if not cap.grab():
                raise ValueError("Prepared clip has too few frames")
            if frame_number in SAMPLES:
                ok, image = cap.retrieve()
                filename = folder / f"{frame_number:04}.jpg"
                if not ok or not cv2.imwrite(str(filename), image, [cv2.IMWRITE_JPEG_QUALITY,97]):
                    raise OSError(f"Could not save reference {frame_number}")
                second = frame_number / ANALYSIS_FPS
                samples.append({
                    "frame": frame_number,
                    "second": second,
                    "original_second": START_SECONDS + second,
                    "image": filename.relative_to(ROOT).as_posix(),
                    "sha256": pilot.digest(filename),
                })
        if cap.grab():
            raise ValueError("Prepared clip has too many frames")
    finally:
        cap.release()
    pilot.write_json(ROOT / "reference_manifest.json", {
        "source_sha256": pilot.digest(SOURCE),
        "clip_sha256": pilot.digest(segment),
        "analysis_fps": ANALYSIS_FPS,
        "start_second": START_SECONDS,
        "duration": DURATION,
        "samples": samples,
    })


def process(segment):
    pilot.choose_device()
    _, checkpoint, ball_class, imgsz = checkpoint_configs()[0]
    frames = DURATION * ANALYSIS_FPS
    people_ms = []
    ball_ms = []
    players = ROOT / "players"
    ball = ROOT / "ball"
    team_tracking.run(video=segment, output=players, max_frames=frames, frame_timings=people_ms)
    track_ball.run(
        video=segment, output=ball, model=checkpoint, max_frames=frames,
        players_csv=players / "tracks.csv", ball_class=ball_class, imgsz=imgsz,
        frame_timings=ball_ms,
    )
    if len(people_ms) != frames or len(ball_ms) != frames:
        raise ValueError("Timing length differs from video")
    pilot.write_json(ROOT / "frame_processing_ms.json", {
        "players": people_ms,
        "ball": ball_ms,
        "scope": (
            "Measured separate passes. Includes decode, tracking, annotation and writing. "
            "Excludes packaging and browser."
        ),
    })
    video_dashboard.prepare(players / "tracks.csv", ball / "ball_tracks.csv", ROOT / "bundle")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "process"))
    options = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    segment = ROOT / "segment.mp4"
    if options.stage == "prepare":
        if segment.exists():
            raise FileExistsError(segment)
        stage_video(segment)
        stage_samples(segment)
    else:
        process(segment)
