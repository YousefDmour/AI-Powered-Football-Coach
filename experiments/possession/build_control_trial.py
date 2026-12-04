"""Reapply bounded team smoothing and export a synchronized control review bundle."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
import cv2
from vision.team_colors import StableTeamSmoother, PALETTE
from vision.video_dashboard import load_timeline, prepare


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source, output):
    if output.exists():
        raise FileExistsError(output)
    metadata=json.loads((source/'players/summary.json').read_text())
    ball_meta=json.loads((source/'ball/summary.json').read_text())
    video=Path(ball_meta['source'])
    assert digest(video)==ball_meta['source_sha256']
    fps=metadata['source_fps']; cuts=set(metadata['scene_cuts'])
    smoother=StableTeamSmoother(fps); rows=[]; previous=None
    with (source/'players/tracks.csv').open(newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames
        for row in reader:
            n=int(row['source_frame'])
            if n!=previous and n in cuts:smoother.reset()
            previous=n
            row['team']=smoother.update(row['track_id'],row['raw_team'],n) if row['track_id'] else 'unknown'
            rows.append(row)
    for name in ('players','ball'): (output/name).mkdir(parents=True)
    players=output/'players/tracks.csv'
    with players.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    metadata.update(team_smoothing='bounded_causal_0.3s',source_sha256=digest(video),
                    derived_from_tracks_sha256=digest(source/'players/tracks.csv'),
                    label_counts=dict(Counter(r['team'] for r in rows)),
                    team_assigned_detections=sum(r['team'] in ('team_a','team_b') for r in rows))
    (output/'players/summary.json').write_text(json.dumps(metadata,indent=2))
    ball_meta.update(cached_players_csv=str(players.resolve()),
                     derived_from_ball_sha256=digest(source/'ball/ball_tracks.csv'),
                     notes='Ball measurements unchanged; only cached team labels refined.')
    (output/'ball/summary.json').write_text(json.dumps(ball_meta,indent=2))
    (output/'ball/ball_tracks.csv').write_bytes((source/'ball/ball_tracks.csv').read_bytes())
    context=source/'ball/control_context.json'
    if context.exists():
        cache=json.loads(context.read_text(encoding='utf-8'))
        if cache['players_sha256']!=digest(players):
            raise ValueError('Context cache cannot be reused after changing player rows')
        shutil.copyfile(context,output/'ball/control_context.json')
    data=load_timeline(players,output/'ball/ball_tracks.csv')
    by_frame={}
    for row in rows:by_frame.setdefault(int(row['source_frame']),[]).append(row)
    cap=cv2.VideoCapture(str(video));cap.set(1,metadata['source_start_frame'])
    w,h=int(cap.get(3)),int(cap.get(4))
    writer=cv2.VideoWriter(str(output/'ball/ball_and_teams.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():raise OSError('Cannot create control video')
    try:
        for row in data['frames']:
            ok,im=cap.read()
            if not ok:raise ValueError('Video ended before timeline')
            estimate=row['possession'];owner=estimate['track_id']
            for p in by_frame.get(row['source_frame'],[]):
                l,t,r,b=[int(p[k]) for k in ('x1','y1','x2','y2')]
                color=(0,200,0) if owner and p['track_id']==owner else PALETTE.get(p['team'],PALETTE['unknown'])
                cv2.rectangle(im,(l,t),(r,b),color,3 if owner and p['track_id']==owner else 1)
                cv2.putText(im,p['track_id'],(l,max(58,t-4)),0,.4,color,1)
                if owner and p['track_id']==owner:
                    cv2.putText(im,'CONTROL '+owner,(l,max(80,t-20)),0,.6,(0,220,0),2)
            if row['ball']:
                point=tuple(round(row['ball'][key]) for key in ('x','y'))
                cv2.circle(im,point,12,(0,180,255),2)
            cv2.rectangle(im,(0,0),(w,44),(25,30,25),-1)
            cv2.putText(im,f"Visible control: {estimate['team']} | {estimate['reason']} | frame {row['source_frame']}",(15,28),0,.65,(240,240,235),1)
            writer.write(im)
    finally:
        cap.release();writer.release()
    prepare(players,output/'ball/ball_tracks.csv',output/'bundle')
    print('Final control:',data['frames'][-1]['possession'],flush=True)
    print('Reasons:',dict(Counter(f['possession']['reason'] for f in data['frames'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();build(args.source,args.output)
