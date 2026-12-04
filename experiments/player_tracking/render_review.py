"""Render an aligned browser-playable comparison of anonymous player tracks."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from vision.team_colors import PALETTE

PANEL_SIZE = (960, 540)
HEADER = 42
OUTPUT_SIZE = (1920, 582)


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _integer(value, name, minimum=0):
    if isinstance(value, bool):
        raise ValueError(f'Invalid {name}')
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'Invalid {name}') from error
    if not math.isfinite(number) or number != int(number) or number < minimum:
        raise ValueError(f'Invalid {name}')
    return int(number)


def _load(directory):
    summary_path = directory/'summary.json'
    tracks_path = directory/'tracks.csv'
    summary = json.loads(summary_path.read_text(encoding='utf-8-sig'))
    source = Path(summary['source'])
    if not source.is_absolute() or not source.is_file():
        raise ValueError('Summary source must be an existing absolute video path')
    fps = float(summary['source_fps'])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid source FPS')
    start = _integer(summary['source_start_frame'], 'start frame')
    count = _integer(summary['processed_frames'], 'processed frame count', 1)
    if summary.get('stride') != 1:
        raise ValueError('Comparison requires consecutive stride-one tracks')
    grouped = {}
    previous = None
    with tracks_path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'source_frame', 'track_id', 'team', 'x1', 'y1', 'x2', 'y2'}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError('Track CSV is missing drawing fields')
        for row in reader:
            frame = _integer(row['source_frame'], 'row source frame')
            if not start <= frame < start+count or (previous is not None and frame < previous):
                raise ValueError('Track rows must be ordered inside the summary frame window')
            previous = frame
            if row.get('time_seconds') is not None and not math.isclose(float(row['time_seconds']), frame/fps, rel_tol=0, abs_tol=1e-6):
                raise ValueError('Track timestamp differs from the source timeline')
            box = tuple(float(row[key]) for key in ('x1','y1','x2','y2'))
            if not all(math.isfinite(n) for n in box) or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError('Drawing requires finite positive measured boxes')
            grouped.setdefault(frame, []).append(dict(row, bbox=box))
    return summary, source.resolve(), fps, start, count, grouped


def _panel(image, rows):
    target_width, target_height = PANEL_SIZE
    height, width = image.shape[:2]
    scale = min(target_width/width, target_height/height)
    resized_width, resized_height = round(width*scale), round(height*scale)
    offset_x, offset_y = (target_width-resized_width)//2, (target_height-resized_height)//2
    panel = np.zeros((target_height,target_width,3), dtype=np.uint8)
    panel[offset_y:offset_y+resized_height,offset_x:offset_x+resized_width] = cv2.resize(
        image,(resized_width,resized_height),interpolation=cv2.INTER_AREA)
    scale_x, scale_y = resized_width/width, resized_height/height
    for row in rows:
        box = row['bbox']
        x1,x2 = [int(np.clip(round(x*scale_x)+offset_x,0,target_width-1)) for x in (box[0],box[2])]
        y1,y2 = [int(np.clip(round(y*scale_y)+offset_y,0,target_height-1)) for y in (box[1],box[3])]
        color = PALETTE.get(row['team'],PALETTE['unknown'])
        cv2.rectangle(panel,(x1,y1),(x2,y2),color,1,cv2.LINE_AA)
        identity = row['track_id'].strip()
        if not identity or identity.lower() in {'none','nan'}:
            identity = '?'
        text = f'{identity} {row["team"]}'
        font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, .32, 1
        (text_width,text_height),baseline = cv2.getTextSize(text,font,font_scale,thickness)
        text_x = max(0,min(x1,target_width-text_width-3))
        text_y = max(text_height+3,y1-3)
        cv2.rectangle(panel,(text_x,text_y-text_height-2),
                      (min(target_width-1,text_x+text_width+2),min(target_height-1,text_y+baseline+1)),
                      (18,18,18),-1)
        cv2.putText(panel,text,(text_x+1,text_y),font,font_scale,color,thickness,cv2.LINE_AA)
    return panel


def _verify_video(path, fps, count):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Rendered WebM cannot be reopened')
        if not math.isclose(cap.get(cv2.CAP_PROP_FPS),fps,rel_tol=0,abs_tol=.001):
            raise ValueError('Rendered WebM FPS differs from its tracking timeline')
        if (round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != OUTPUT_SIZE:
            raise ValueError('Rendered WebM has unexpected dimensions')
        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (OUTPUT_SIZE[1],OUTPUT_SIZE[0]):
                raise ValueError('Rendered WebM decoded an invalid frame size')
            decoded += 1
        if decoded != count:
            raise ValueError(f'Rendered WebM has {decoded} frames; expected {count}')
    finally:
        cap.release()


def render_pair(baseline_dir, candidate_dir, output_path, *, save_midpoint=True):
    """Render two 960x540 panels and a 42px header without replacing files."""
    baseline_dir, candidate_dir = Path(baseline_dir).resolve(),Path(candidate_dir).resolve()
    output_path = Path(output_path).resolve()
    snapshot_path = output_path.with_suffix('.jpg')
    if output_path.suffix.lower() != '.webm':
        raise ValueError('Review output must use a .webm extension')
    if output_path.exists() or (save_midpoint and snapshot_path.exists()):
        raise FileExistsError('Review video or snapshot already exists; existing files preserved')
    base, source, fps, start, count, base_rows = _load(baseline_dir)
    candidate, other_source, other_fps, other_start, other_count, candidate_rows = _load(candidate_dir)
    if (source != other_source or not math.isclose(fps,other_fps,rel_tol=0,abs_tol=1e-9)
            or start != other_start or count != other_count
            or base.get('source_sha256') != candidate.get('source_sha256')):
        raise ValueError('Baseline and candidate must describe the same source and frame window')
    if _digest(source) != base['source_sha256']:
        raise ValueError('Source video differs from its recorded SHA256')
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened() or not math.isclose(cap.get(cv2.CAP_PROP_FPS),fps,rel_tol=0,abs_tol=.001):
        cap.release()
        raise ValueError('Source video cannot be opened at the recorded FPS')
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,start):
        cap.release()
        raise ValueError('Source video cannot seek to the requested first frame')
    output_path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with TemporaryDirectory(prefix='player-pair-',dir=output_path.parent) as temporary:
            staged = Path(temporary)/'comparison.webm'
            staged_jpg = Path(temporary)/'midpoint.jpg'
            writer = cv2.VideoWriter(str(staged),cv2.VideoWriter_fourcc(*'VP80'),fps,OUTPUT_SIZE)
            if not writer.isOpened():
                writer.release()
                raise OSError('VP8 WebM encoder is unavailable')
            try:
                for offset in range(count):
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError(f'Source video ends before frame {start+offset}')
                    frame_number = start+offset
                    combined = np.zeros((OUTPUT_SIZE[1],OUTPUT_SIZE[0],3),dtype=np.uint8)
                    combined[:HEADER] = (24,28,32)
                    combined[HEADER:,:PANEL_SIZE[0]] = _panel(image,base_rows.get(frame_number,[]))
                    combined[HEADER:,PANEL_SIZE[0]:] = _panel(image,candidate_rows.get(frame_number,[]))
                    for label,x in [('BASELINE',14),('CANDIDATE',974)]:
                        caption = f'{label}  |  frame {frame_number}  |  anonymous IDs'
                        cv2.putText(combined,caption,(x,27),cv2.FONT_HERSHEY_SIMPLEX,.61,
                                    (238,240,242),1,cv2.LINE_AA)
                    cv2.line(combined,(960,0),(960,OUTPUT_SIZE[1]-1),(100,100,100),1)
                    writer.write(combined)
                    if save_midpoint and offset == count//2:
                        if not cv2.imwrite(str(staged_jpg),combined):
                            raise OSError('Could not save representative comparison frame')
                    if (offset+1) % 50 == 0:
                        print(f'rendered {offset+1}/{count}',flush=True)
            finally:
                writer.release()
            _verify_video(staged,fps,count)
            if output_path.exists() or (save_midpoint and snapshot_path.exists()):
                raise FileExistsError('Review destination appeared while rendering; existing files preserved')
            staged.rename(output_path)
            if save_midpoint:
                staged_jpg.rename(snapshot_path)
    finally:
        cap.release()
    result = dict(output=str(output_path),source=str(source),source_sha256=base['source_sha256'],
                  baseline_tracks_sha256=_digest(baseline_dir/'tracks.csv'),
                  candidate_tracks_sha256=_digest(candidate_dir/'tracks.csv'),
                  fps=fps,source_start_frame=start,processed_frames=count,
                  dimensions=list(OUTPUT_SIZE),codec='VP8',output_sha256=_digest(output_path),
                  snapshot=str(snapshot_path) if save_midpoint else None,
                  notes='Side-by-side diagnostic replay. Team colors follow saved clip-specific classifications; IDs are anonymous. No ground truth is used for drawing.')
    print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    render_pair(args.baseline,args.candidate,args.output)


if __name__ == '__main__':
    main()
