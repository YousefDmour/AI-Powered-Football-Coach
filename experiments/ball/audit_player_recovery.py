"""Audit measured player boxes lost around the start of a tracked run."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from vision.possession import Possession
from . import run_ball_pilot as pilot


def overlap(first, second):
    left, top, right, bottom = first
    x1, y1, x2, y2 = second
    intersection = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    union = (right-left)*(bottom-top) + (x2-x1)*(y2-y1) - intersection
    return intersection / union if union else 0


def box(row):
    return [float(row[key]) for key in ('x1', 'y1', 'x2', 'y2')]


def main(root):
    ball_summary = pilot.read_json(root/'ball/summary.json')
    player_summary = pilot.read_json(root/'players/summary.json')
    source = Path(ball_summary['source'])
    assert Path(player_summary['source']).resolve() == source.resolve()
    assert pilot.digest(source) == ball_summary['source_sha256']
    assert all(ball_summary[k] == player_summary[k] for k in
               ('source_fps','source_start_frame','processed_frames'))
    cuts = set(ball_summary['scene_cuts']) | set(player_summary['scene_cuts'])
    players = defaultdict(list)
    with (root/'players/tracks.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        for row in reader:
            players[int(row['source_frame'])].append(row)
    cap = pilot.cv2.VideoCapture(str(source))
    detector = pilot.YOLO(str(pilot.BASELINE))
    recovered = []
    confirmed_labels = {}
    try:
        with (root/'ball/ball_tracks.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                n = int(row['source_frame'])
                if row['state'] != 'observed' or cuts.intersection((n+1,n+2)):
                    continue
                ball = {key: float(row[key]) for key in ('x','y')}
                if Possession.closest(ball, players[n]):
                    continue
                future = {p['track_id']: p for p in players[n+2] if p['team'] in ('team_a','team_b')}
                existing = {p['track_id'] for p in players[n]}
                candidates = [(p, future[p['track_id']]) for p in players[n+1]
                              if p['track_id'] and p['track_id'] in future and p['track_id'] not in existing
                              and p['raw_team'] == future[p['track_id']]['team']]
                if not candidates:
                    continue
                cap.set(pilot.cv2.CAP_PROP_POS_FRAMES,n)
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode frame {n}')
                det = detector.predict(image, classes=[0], conf=.55, imgsz=1280, device=0, verbose=False)[0].boxes
                matches = []
                for bounds, conf in zip(det.xyxy.tolist(), det.conf.tolist()):
                    if any(overlap(bounds, box(p)) >= .35 for p in players[n]):
                        continue
                    for next_row, later in candidates:
                        if overlap(bounds, box(next_row)) < .65:
                            continue
                        added = dict(next_row, source_frame=n, time_seconds=row['time_seconds'],
                                     team=later['team'], detection_confidence=conf, detector_id='')
                        added.update(zip(('x1','y1','x2','y2'), bounds))
                        if Possession.closest(ball,[added,*players[n]]) == (added['track_id'],added['team']):
                            matches.append(added)
                if len(matches) == 1:
                    added = matches[0]
                    recovered.append(added)
                    # The same track has matching shirt evidence at n+1 and n+2.
                    confirmed_labels[n+1, added['track_id']] = added['team']
    finally:
        cap.release()
    out = root/'players_recovery_trial'
    out.mkdir(exist_ok=True)
    for row in recovered:
        players[int(row['source_frame'])].append(row)
    for (n, track), team in confirmed_labels.items():
        for row in players[n]:
            if row['track_id'] == track and row['team'] == 'unknown':
                row['team'] = team
    with (out/'tracks.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(row for n in sorted(players) for row in players[n])
    pilot.write_json(out/'report.json', dict(source_sha256=ball_summary['source_sha256'],recovered=recovered))
    print([(r['source_frame'],r['track_id'],r['team']) for r in recovered])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
