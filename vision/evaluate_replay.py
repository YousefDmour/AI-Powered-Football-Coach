"""Evaluate a saved replay against source-bound ball annotations and control review."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from vision.evaluate_ball import evaluate
from vision.video_dashboard import load_timeline


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assess(root, annotations):
    root,annotations=Path(root),Path(annotations)
    meta=json.loads((root/'ball/summary.json').read_text(encoding='utf-8'))
    labels=json.loads(annotations.read_text(encoding='utf-8'))
    if labels.get('source_sha256')!=meta.get('source_sha256') or digest(meta['source'])!=meta['source_sha256']:
        raise ValueError('Evaluation source hash mismatch')
    samples=labels['frames'];numbers=[r['source_frame'] for r in samples]
    if len(set(numbers))!=len(numbers):raise ValueError('Duplicate annotation frame')
    start=meta['source_start_frame'];end=start+meta['processed_frames']
    if any(type(n) is not int or not start<=n<end for n in numbers):raise ValueError('Annotation outside processed window')
    for sample in samples:
        if sample['visibility'] not in ('visible','not_visible','uncertain'):
            raise ValueError('Invalid visibility label')
        if sample['visibility']=='visible':
            center=sample.get('center')
            import math
            if not isinstance(center,list) or len(center)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in center):
                raise ValueError('Invalid reference center')
    timeline=load_timeline(root/'players/tracks.csv',root/'ball/ball_tracks.csv')
    frames=timeline['frames'];control=[r['possession'] for r in frames if 'possession' in r]
    ball=evaluate(pd.read_csv(root/'ball/ball_tracks.csv'),samples)
    baseline=load_timeline(root/'players/tracks.csv',root/'ball/ball_tracks.csv',use_control_context=False)
    changes=[dict(source_frame=a['source_frame'],before=a['possession']['team'],after=b['possession']['team'])
             for a,b in zip(baseline['frames'],frames)
             if 'possession' in a and a['possession']['team']!=b['possession']['team']]
    return dict(source_sha256=meta['source_sha256'],annotations_sha256=digest(annotations),
                players_sha256=digest(root/'players/tracks.csv'),ball_tracks_sha256=digest(root/'ball/ball_tracks.csv'),
                frames=len(frames),fps=timeline['fps'],ball=ball,
                context_decision_changes=changes,
                observed_ball_frames=sum(r['ball'] is not None for r in frames),
                control_counts=dict(Counter(r['team'] for r in control)),
                abstention_reasons=dict(Counter(r['reason'] for r in control)),
                validation_complete=False,
                limits='Sparse assistant-reviewed same-match sample. No independent possession labels, false-positive rate without absent-ball labels, or full-match accuracy established. Counts are coverage, not accuracy.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('annotations',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=assess(args.root,args.annotations)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('ball',)},indent=2))
    print({k:v for k,v in report['ball'].items() if k!='details'})
