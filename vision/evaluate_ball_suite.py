"""Score fixed, source-verified ball review cases without interpreting coverage as accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from vision.evaluate_ball import evaluate


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_case(case, model_hash):
    tracks,annotations=Path(case['tracks']),Path(case['annotations'])
    meta=json.loads(tracks.with_name('summary.json').read_text(encoding='utf-8'))
    review=json.loads(annotations.read_text(encoding='utf-8'))
    if meta['model_sha256']!=model_hash or digest(meta['model'])!=model_hash:
        raise ValueError('Model checkpoint mismatch')
    if meta['source_sha256']!=review['source_sha256'] or digest(meta['source'])!=review['source_sha256']:
        raise ValueError('Source video mismatch')
    start,count=meta['source_start_frame'],meta['processed_frames']
    table=pd.read_csv(tracks)
    if table['source_frame'].tolist()!=list(range(start,start+count)):
        raise ValueError('Incomplete or duplicate track timeline')
    numbers=[r['source_frame'] for r in review['frames']]
    if len(numbers)!=len(set(numbers)) or any(type(n) is not int or not start<=n<start+count for n in numbers):
        raise ValueError('Invalid annotation frame window')
    for row in review['frames']:
        if row['visibility'] not in ('visible','not_visible','uncertain'):
            raise ValueError('Unknown reference visibility')
        if row['visibility']=='visible':
            import math
            point=row.get('center')
            if not isinstance(point,list) or len(point)!=2 or not all(isinstance(v,(float,int)) and math.isfinite(v) and v>=0 for v in point):
                raise ValueError('Invalid reference position')
    score=evaluate(table,review['frames'])
    return dict(score=score,source_sha256=meta['source_sha256'],tracks_sha256=digest(tracks),
                annotations_sha256=digest(annotations),processed_frames=count,
                observed_frames=int(table.state.eq('observed').sum()))


def run(manifest):
    data=json.loads(Path(manifest).read_text(encoding='utf-8'));cases={}
    for case in data['cases']:
        if case['name'] in cases:raise ValueError('Duplicate case name')
        cases[case['name']]=score_case(case,data['model_sha256'])
    keys=('visible_annotated_frames','correct_centers','wrong_centers_on_visible_frames',
          'missed_visible_frames','reviewed_not_visible_frames','false_visible_on_not_visible_frames',
          'uncertain_frames_excluded')
    totals={key:sum(c['score'][key] for c in cases.values()) for key in keys}
    return dict(model_sha256=data['model_sha256'],cases=cases,totals=totals,
                limits=data.get('limits'),validation_complete=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    report=run(args.manifest);args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report['totals'],indent=2))
