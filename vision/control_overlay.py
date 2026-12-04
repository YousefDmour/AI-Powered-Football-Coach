"""Render final causal visible control over original source frames, without inference."""

import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from vision.team_colors import PALETTE


TEAMS = ('team_a', 'team_b')
GREEN = (0, 220, 0)
ORANGE = (0, 180, 255)


def _digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _timeline_bytes(timeline):
    return json.dumps(timeline, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _snapshot(paths):
    return {path: _digest(path) if path.exists() else None for path in paths}


def _unchanged(snapshot):
    if _snapshot(snapshot) != snapshot:
        raise ValueError('Control overlay inputs changed while rendering')


def _box(row):
    values = tuple(float(row[key]) for key in ('x1', 'y1', 'x2', 'y2'))
    if not all(map(math.isfinite, values)) or values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError('Invalid current player geometry')
    return values


def _owner(frame, players, cut=False):
    estimate = frame.get('possession', {})
    if estimate.get('team') not in TEAMS:
        if estimate.get('track_id') is not None:
            raise ValueError('Unresolved control cannot highlight an owner')
        return None
    if cut or frame.get('ball') is None:
        raise ValueError('Assigned control requires a current measured ball without a scene cut')
    matches = [row for row in players if row.get('track_id') == estimate.get('track_id')]
    if len(matches) != 1 or matches[0].get('team') != estimate['team']:
        raise ValueError('Assigned control must match one current player and team')
    return matches[0]


def draw_control_frame(image, frame, players, *, cut=False):
    """Return an annotated copy; an unresolved frame never receives CONTROL ink.

    ``frame`` and ``players`` must concern the same source frame. The renderer
    validates that relationship and the final causal timeline before calling us.
    """
    annotated = image.copy()
    owner = _owner(frame, players, cut)
    for player in players:
        left, top, right, bottom = (round(value) for value in _box(player))
        selected = player is owner
        color = GREEN if selected else PALETTE.get(player.get('team'), PALETTE['unknown'])
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 3 if selected else 1)
        label = player.get('track_id') or '?'
        cv2.putText(annotated, label, (left, max(58, top - 4)), 0, .4, color, 1, cv2.LINE_AA)
        if selected:
            cv2.putText(annotated, 'CONTROL ' + label, (left, max(80, top - 20)),
                        0, .6, GREEN, 2, cv2.LINE_AA)
    if frame.get('ball') is not None:
        point = tuple(round(frame['ball'][key]) for key in ('x', 'y'))
        cv2.circle(annotated, point, 12, ORANGE, 2)
    estimate = frame.get('possession', {})
    cv2.rectangle(annotated, (0, 0), (image.shape[1], 44), (25, 30, 25), -1)
    cv2.putText(annotated,
                f"Visible control: {estimate.get('team', 'unknown')} | "
                f"{estimate.get('reason', 'unavailable')} | frame {frame['source_frame']}",
                (15, 28), 0, .65, (240, 240, 235), 1, cv2.LINE_AA)
    return annotated


def _inputs(players_csv, ball_csv, supplied_timeline):
    # Import lazily so video_dashboard.prepare can call this renderer later.
    from vision.video_dashboard import load_timeline
    from vision.control_profiles import validate_timeline_profile, profile_inventory

    player_summary = players_csv.with_name('summary.json')
    ball_summary = ball_csv.with_name('summary.json')
    people, ball = _read(player_summary), _read(ball_summary)
    source = Path(ball['source']).resolve()
    expected = ball.get('source_sha256')
    if (not isinstance(expected, str) or len(expected) != 64
            or any(character not in '0123456789abcdef' for character in expected)
            or people.get('source_sha256') != expected
            or Path(people['source']).resolve() != source):
        raise ValueError('Control overlay requires matching source hash provenance')
    context = ball_csv.with_name('control_context.json')
    snapshot = _snapshot((source, players_csv, ball_csv, player_summary, ball_summary, context))
    if snapshot[source] != expected:
        raise ValueError('Control overlay source hash mismatch')
    # Copy caller-owned data before any media IO; future mutation cannot change ink.
    timeline_data = _timeline_bytes(supplied_timeline)
    timeline = json.loads(timeline_data)
    profile = validate_timeline_profile(timeline)
    snapshot.update(_snapshot(Path(record['path']) for record in profile_inventory(timeline)))
    rebuilt = load_timeline(players_csv, ball_csv, control_profile=profile)
    if timeline != rebuilt or timeline.get('possession_method') != 'causal_visible_foot_control':
        raise ValueError('Control overlay timeline differs from current causal inputs')
    start, count, fps = ball['source_start_frame'], ball['processed_frames'], timeline['fps']
    if type(start) is not int or type(count) is not int or start < 0 or count < 1:
        raise ValueError('Invalid control overlay source window')
    geometry = defaultdict(list)
    seen = defaultdict(set)
    with players_csv.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            number = int(row['source_frame'])
            _box(row)
            identity = row.get('track_id')
            if identity and identity in seen[number]:
                raise ValueError('Duplicate anonymous player in current frame')
            if identity:
                seen[number].add(identity)
            geometry[number].append(row)
    cuts = set(people.get('scene_cuts', [])) | set(ball.get('scene_cuts', []))
    for frame in timeline['frames']:
        _owner(frame, geometry[frame['source_frame']], frame['source_frame'] in cuts)
    _unchanged(snapshot)
    return source, start, count, fps, timeline, geometry, cuts, snapshot, timeline_data


def _check_video(path, fps, size, count):
    check = cv2.VideoCapture(str(path))
    try:
        if (not check.isOpened()
                or not math.isclose(check.get(cv2.CAP_PROP_FPS), fps, rel_tol=0, abs_tol=.001)
                or tuple(int(check.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,
                                                        cv2.CAP_PROP_FRAME_HEIGHT)) != size):
            raise ValueError('Encoded control video FPS or dimensions differ from source')
        decoded = sum(1 for _ in iter(check.grab, False))
        if decoded != count:
            raise ValueError('Encoded control video frame count differs from timeline')
    finally:
        check.release()


def render_control_video(players_csv, ball_csv, timeline, output_mp4):
    """Publish a new MP4 of the raw source window with final control decisions.

    The supplied timeline must equal load_timeline's current causal reconstruction.
    Source/track/summary/context bytes are checked before and after rendering.
    No inference, label smoothing or backfilling is performed here. Existing
    destinations are preserved; incomplete or mismatched videos are never published.
    The returned report binds the produced video to its exact inputs.
    """
    players_csv, ball_csv, output = map(lambda path: Path(path).resolve(),
                                       (players_csv, ball_csv, output_mp4))
    if output.exists():
        raise FileExistsError(output)
    if output.suffix.lower() != '.mp4':
        raise ValueError('Control overlay output must be an MP4 path')
    source, start, count, fps, timeline, geometry, cuts, snapshot, timeline_data = _inputs(
        players_csv, ball_csv, timeline)
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened() or not math.isclose(cap.get(cv2.CAP_PROP_FPS), fps,
                                                rel_tol=0, abs_tol=.001):
            raise ValueError('Raw source video FPS differs from timeline')
        size = tuple(int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,
                                                  cv2.CAP_PROP_FRAME_HEIGHT))
        if min(size) < 2:
            raise ValueError('Raw source video has invalid dimensions')
        for frame in timeline['frames']:
            point = frame.get('ball')
            if point is not None and not (0 <= point['x'] < size[0] and 0 <= point['y'] < size[1]):
                raise ValueError('Measured ball lies outside raw source image')
        # Sequential grabs guarantee the original frame offset without relying on
        # a codec's approximate seek to a preceding keyframe.
        for _ in range(start):
            if not cap.grab():
                raise ValueError('Raw source ends before requested source window')
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='control-overlay-', dir=output.parent) as temporary:
            staged = Path(temporary) / 'control.mp4'
            writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            try:
                if not writer.isOpened():
                    raise OSError('Cannot create MP4 control overlay')
                for frame in timeline['frames']:
                    ok, image = cap.read()
                    if not ok or (image.shape[1], image.shape[0]) != size:
                        raise ValueError('Raw source ends or changes dimensions before timeline')
                    number = frame['source_frame']
                    writer.write(draw_control_frame(image, frame, geometry[number], cut=number in cuts))
            finally:
                writer.release()
            _check_video(staged, fps, size, count)
            _unchanged(snapshot)
            report = dict(method='final_causal_visible_control_overlay',
                          source=str(source), source_sha256=snapshot[source],
                          source_start_frame=start, processed_frames=count, fps=fps,
                          width=size[0], height=size[1],
                          timeline_sha256=hashlib.sha256(timeline_data).hexdigest(),
                          input_sha256={str(path): value for path, value in snapshot.items()},
                          renderer_sha256=_digest(Path(__file__)), output_sha256=_digest(staged),
                          output=str(output),
                          limits='Experimental visible foot control; anonymous IDs; no inferred events.')
            # Windows rename is atomic and refuses an existing destination. On
            # POSIX rename can replace it, so use an exclusive same-filesystem link.
            if os.name == 'nt':
                os.rename(staged, output)
            else:
                os.link(staged, output)
    finally:
        cap.release()
    return report
