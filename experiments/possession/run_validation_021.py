"""Run the frozen enhanced pipeline before independent control review labels."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
PHASE=ROOT/'outputs/vision/control_validation_021'

def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2)

def verify_protocol(protocol):
    if digest(PHASE/'review_plan.json')!=protocol['review_plan_sha256']:raise ValueError('Fixed sample plan changed')
    for filename,expected in protocol['frozen_code_sha256'].items():
        if digest(filename)!=expected:raise ValueError('Control/model code changed after sample selection')

def run(cases):
    protocol=read(PHASE/'protocol.json');verify_protocol(protocol)
    plan=read(PHASE/'review_plan.json');sources={row['id']:row for row in plan['sources']}
    if len(set(cases))!=len(cases) or any(n not in sources for n in cases):raise ValueError('Invalid source set')
    (PHASE/'runs').mkdir(exist_ok=True);records=[]
    for sid in cases:
        verify_protocol(protocol);source=sources[sid]
        if digest(source['video'])!=source['source_sha256']:raise ValueError('Original video changed')
        output=PHASE/'runs'/sid
        if output.exists():raise FileExistsError('Earlier inference is preserved; do not overwrite')
        start=time.perf_counter()
        with (PHASE/'runs'/f'{sid}.log').open('x',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-m','vision.process_replay',source['video'],str(output),
                '--frames',str(source['count']),'--ball-profile','enhanced'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        summary=read(output/'ball/summary.json')
        if summary['processed_frames']!=source['count'] or summary['source_sha256']!=source['source_sha256']:raise ValueError('Inference window/source differs')
        paths=[output/'players/tracks.csv',output/'ball/ball_tracks.csv',output/'bundle/data.json']
        record=dict(id=sid,source_sha256=source['source_sha256'],frames=source['count'],wall_seconds=time.perf_counter()-start,
            output=str(output),artifacts_sha256={str(path):digest(path) for path in paths},labels_used_for_inference=False)
        write(output/'frozen_before_review.json',record);records.append(record)
        print('INFERENCE_READY',sid,source['count'],'frames; no reviewer labels used',flush=True)
    verify_protocol(protocol)
    write(PHASE/'runs'/('complete_'+'_'.join(cases)+'.json'),dict(sources=records,profile='enhanced',protocol_sha256=digest(PHASE/'protocol.json'),labels_status='pending',parameters_tuned=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--sources',nargs='+',required=True)
    run(parser.parse_args().sources)

if __name__=='__main__':main()
