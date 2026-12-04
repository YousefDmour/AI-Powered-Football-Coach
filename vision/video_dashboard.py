"""Package aligned player and ball tracks for playback in the local dashboard."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from project_paths import VISION_OUTPUT_DIR
from vision.validation import validate_cache
from vision.control_profiles import create_control, control_profile_metadata
from vision.control_context import load_context

ROOT = VISION_OUTPUT_DIR / "video_dashboard"
BUNDLE = ROOT / "bundle"


def _rows(path, start, end, fps):
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            frame = int(row["source_frame"])
            if not start <= frame < end or not math.isclose(
                float(row["time_seconds"]), frame / fps, rel_tol=0, abs_tol=1e-6
            ):
                raise ValueError(f"Frame or timestamp outside the expected timeline in {path}")
            yield frame, row


def load_timeline(players_csv, ball_csv, *, use_control_context=True, control_profile="standard"):
    players = json.loads(players_csv.with_name("summary.json").read_text(encoding="utf-8"))
    ball = json.loads(ball_csv.with_name("summary.json").read_text(encoding="utf-8"))
    player_hash, ball_hash = players.get("source_sha256"), ball.get("source_sha256")
    if player_hash is not None and ball_hash is not None and player_hash != ball_hash:
        raise ValueError("Player and ball source hashes differ")
    fps = ball["source_fps"]
    start = ball["source_start_frame"]
    count = ball["processed_frames"]
    if count < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("The tracked video must have a valid frame count and frame rate")
    validate_cache(players, ball["source"], start, count)
    if (
        Path(ball["cached_players_csv"]).resolve() != players_csv.resolve()
        or players["source_fps"] != fps
        or players.get("source_start_frame", 0) != start
        or players["processed_frames"] != count
        or players["stride"] != 1
    ):
        raise ValueError("Player and ball tracks must come from the same frame window")

    context = (load_context(ball_csv.with_name('control_context.json'), players_csv, ball_csv, ball)
               if use_control_context else {})
    people = [{} for _ in range(count)]
    geometry = [[] for _ in range(count)]
    with players_csv.open(encoding="utf-8", newline="") as source:
        fields = csv.DictReader(source).fieldnames or ()
    # An empty current-schema CSV still provides evidence that no person was
    # detected. Legacy files lacking geometry retain their previous behavior.
    has_geometry = {"x1", "y1", "x2", "y2"}.issubset(fields)
    for frame, row in _rows(players_csv, start, start + count, fps):
        if has_geometry:
            if row.get('track_id') in context.get(frame, {}):
                row['control_context'] = 'contested'
            geometry[frame - start].append(row)
        labels = people[frame - start]
        key = row["track_id"] or object()
        label = row["team"] if row["track_id"] else "unknown"
        labels[key] = label if labels.get(key, label) == label else "unknown"

    frames = []
    possession = create_control(fps, control_profile)
    if control_profile != "standard" and not has_geometry:
        raise ValueError(f"{control_profile.title()} control requires current player geometry")
    cuts = set(ball.get("scene_cuts", [])) | set(players.get("scene_cuts", []))
    for frame, row in _rows(ball_csv, start, start + count, fps):
        if frame != start + len(frames):
            raise ValueError("Ball tracks must contain one row per consecutive frame")
        counts = Counter(people[frame - start].values())
        state = row["state"]
        if state not in {"observed", "pending", "unknown"}:
            raise ValueError(f"Invalid ball state: {state}")
        position = None
        if state == "observed":
            x, y = float(row["x"]), float(row["y"])
            if not all(math.isfinite(value) and value >= 0 for value in (x, y)):
                raise ValueError("Invalid ball position")
            position = {"x": x, "y": y}
        frames.append({
            "source_frame": frame,
            "team_a": counts["team_a"],
            "team_b": counts["team_b"],
            "unclassified": sum(n for label, n in counts.items()
                                if label not in {"team_a", "team_b", "official_candidate"}),
            "ball": position,
        })
        if (row.get("head_filter_applied") or "").strip().lower() in {"1", "true", "yes"}:
            reason = row.get("head_filter_reason")
            if (state != "unknown" or position is not None
                    or (row.get("x") or "").strip() or (row.get("y") or "").strip()
                    or reason != "persistent_anatomical_head_attachment_suspect"):
                raise ValueError("Head-filter metadata requires an unknown ball with no position and a known reason")
            frames[-1]["ball_filter"] = {"method": "anatomical_head026", "reason": reason}
        if has_geometry:
            team, _ = possession.update(position, geometry[frame-start], frame in cuts)
            frames[-1]["possession"] = possession.last.copy()
    if len(frames) != count:
        raise ValueError("Incomplete ball timeline")
    if has_geometry:
        totals = dict.fromkeys(("team_a", "team_b", "unknown"), 0)
        for frame in frames:
            estimate = frame["possession"]
            totals[estimate["team"]] += 1
            estimate["frames"] = totals.copy()
            total = sum(totals.values())
            known = totals['team_a'] + totals['team_b']
            estimate['control_coverage'] = known / total
            estimate['share_of_confirmed'] = {key: totals[key] / known if known else None
                                               for key in ('team_a', 'team_b')}
    timeline = {"source": "processed_video_replay", "fps": fps, "frames": frames,
                "source_sha256": ball.get("source_sha256"),
                "possession_method": "causal_visible_foot_control" if has_geometry else None}
    if control_profile != "standard":
        timeline["control_profile"] = control_profile_metadata(fps, control_profile)
    return timeline


def _encode_webm(source, destination, timeline):
    import cv2

    cap = cv2.VideoCapture(str(source))
    writer = None
    try:
        fps = timeline["fps"]
        count = len(timeline["frames"])
        if not cap.isOpened() or not math.isclose(cap.get(cv2.CAP_PROP_FPS), fps, abs_tol=0.001):
            raise ValueError("Overlay video cannot be opened at the track frame rate")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(width, height) < 2:
            raise ValueError("Overlay video has invalid dimensions")
        scale = min(1, 960 / width)
        size = (max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2))
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
        if not writer.isOpened():
            raise OSError("VP8 WebM encoder is unavailable")
        for _ in range(count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Overlay video ends before the tracking data")
            writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        if cap.grab():
            raise ValueError("Overlay video is longer than the tracking data")
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    check = cv2.VideoCapture(str(destination))
    try:
        decoded = sum(1 for _ in iter(check.grab, False))
    finally:
        check.release()
    if decoded != count:
        raise ValueError("WebM frame count differs from the timeline")


def prepare(players_csv, ball_csv, output=BUNDLE, *, control_profile="standard"):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    timeline = load_timeline(players_csv, ball_csv, control_profile=control_profile)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="video-bundle-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        if timeline.get("possession_method") == "causal_visible_foot_control":
            from vision.control_overlay import render_control_video
            final_video = Path(temporary) / "final_control.mp4"
            overlay = render_control_video(players_csv, ball_csv, timeline, final_video)
            _encode_webm(final_video, staging / "clip.webm", timeline)
            # Bind the delivered video, not the temporary intermediate MP4 path.
            overlay["intermediate_mp4_sha256"] = overlay.pop("output_sha256")
            overlay.pop("output")
            overlay["video"] = "clip.webm"
            with (staging / "clip.webm").open("rb") as encoded:
                overlay["video_sha256"] = hashlib.file_digest(encoded, "sha256").hexdigest()
            (staging / "overlay.json").write_text(json.dumps(overlay, allow_nan=False), encoding="utf-8")
            timeline["video_overlay"] = {key: overlay[key] for key in (
                "method", "source_sha256", "source_start_frame", "processed_frames",
                "renderer_sha256", "timeline_sha256", "video_sha256")}
        else:
            _encode_webm(ball_csv.with_name("ball_and_teams.mp4"), staging / "clip.webm", timeline)
        (staging / "data.json").write_text(json.dumps(timeline, allow_nan=False), encoding="utf-8")
        staging.rename(output)
    print(f"Prepared {len(timeline['frames'])} synchronized frames in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=Path, default=ROOT / "players" / "tracks.csv")
    parser.add_argument("--ball", type=Path, default=ROOT / "ball" / "ball_tracks.csv")
    parser.add_argument("--output", type=Path, default=BUNDLE)
    parser.add_argument("--control-profile", choices=("standard", "temporal", "guarded"), default="standard")
    args = parser.parse_args()
    prepare(args.players, args.ball, args.output, control_profile=args.control_profile)
