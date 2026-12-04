"""Build a source-bound blinded review of visible ball control (no inference).

Plan schema: control_review_plan021 with sources[{id,video,source_sha256,
start_frame,count,team_labels?}] and samples[{id,source_id,source_frame,stratum?}].
All images/video show original pixels; model output is a separate opt-in reveal.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[2]
ASSETS=ROOT/'vision/control_review_021'
SAFE_ID=re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')
CATEGORIES=('visible_control','none','airborne','contested','keeper_hands','unclear')


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def number(value,name,minimum=0):
    if isinstance(value,bool):raise ValueError(f'{name} must be integer')
    try:n=float(value)
    except (TypeError,ValueError):raise ValueError(f'{name} must be integer') from None
    if not math.isfinite(n) or n!=int(n) or n<minimum:raise ValueError(f'{name} must be integer >= {minimum}')
    return int(n)


def identifier(value,name):
    if not isinstance(value,str) or not SAFE_ID.fullmatch(value):raise ValueError(f'Unsafe {name}')
    return value


def validate_plan(plan,plan_dir):
    if plan.get('schema')!='control_review_plan021':raise ValueError('Unknown review plan schema')
    if not isinstance(plan.get('sources'),list) or not plan['sources']:raise ValueError('Review sources required')
    if not isinstance(plan.get('samples'),list) or not 1<=len(plan['samples'])<=100:raise ValueError('1..100 fixed review samples required')
    sources={}
    for entry in plan['sources']:
        sid=identifier(entry.get('id'),'source id')
        if sid in sources:raise ValueError('Duplicate review source')
        path=Path(entry['video'])
        if not path.is_absolute():path=Path(plan_dir)/path
        path=path.resolve()
        expected=entry.get('source_sha256')
        if not isinstance(expected,str) or not re.fullmatch('[a-f0-9]{64}',expected):raise ValueError('Source SHA256 required')
        if not path.is_file() or digest(path)!=expected:raise ValueError('Review source hash mismatch')
        start=number(entry.get('start_frame',0),'start_frame');count=number(entry.get('count'),'count',1)
        labels=entry.get('team_labels') or {'team_a':'','team_b':''}
        if not isinstance(labels,dict) or any(not isinstance(labels.get(t,''),str) for t in ('team_a','team_b')):raise ValueError('Independent shirt labels must be text')
        sources[sid]=dict(entry,id=sid,video=path,start_frame=start,count=count,team_labels={t:labels.get(t,'') for t in ('team_a','team_b')})
    samples=[];seen=set();frames=set()
    for entry in plan['samples']:
        sample_id=identifier(entry.get('id'),'sample id');sid=entry.get('source_id')
        if sample_id in seen or sid not in sources:raise ValueError('Duplicate sample or unknown source')
        frame=number(entry.get('source_frame'),'source_frame');source=sources[sid]
        if not source['start_frame']<=frame<source['start_frame']+source['count']:raise ValueError('Sample outside source window')
        if (sid,frame) in frames:raise ValueError('Duplicate sampled source frame')
        seen.add(sample_id);frames.add((sid,frame));samples.append(dict(entry,id=sample_id,source_id=sid,source_frame=frame))
    return sources,samples


def validate_reveal(reveal,sources,samples):
    """Keep model evidence separate; bind it without publishing it in manifest."""
    if not isinstance(reveal,dict):raise ValueError('Reveal must be a JSON object')
    bound=reveal.get('sources')
    if isinstance(bound,list):bound={row['id']:row['source_sha256'] for row in bound}
    expected={sid:row['source_sha256'] for sid,row in sources.items()}
    if bound!=expected:raise ValueError('Reveal source hashes differ')
    rows=reveal.get('samples')
    if not isinstance(rows,list):raise ValueError('Reveal samples required')
    mapping={row['id']:row for row in samples};seen=set()
    for row in rows:
        sample_id=row.get('sample_id',row.get('id'))
        if sample_id not in mapping or sample_id in seen:raise ValueError('Reveal sample set differs')
        expected_row=mapping[sample_id]
        if row.get('source_id')!=expected_row['source_id'] or number(row.get('source_frame'),'reveal source_frame')!=expected_row['source_frame']:raise ValueError('Reveal frame differs')
        seen.add(sample_id)
    if seen!=set(mapping):raise ValueError('Reveal must cover the same sampled frames')


def build(plan_file,output,reveal=None):
    import cv2
    plan_file,output=Path(plan_file).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve earlier review and user labels; choose a new directory')
    plan=read_json(plan_file);sources,samples=validate_plan(plan,plan_file.parent)
    reveal_data=read_json(reveal) if reveal is not None else None
    if reveal_data is not None:validate_reveal(reveal_data,sources,samples)
    cv2.setNumThreads(2)
    # Validate every source before creating artifacts.
    for source in sources.values():
        cap=cv2.VideoCapture(str(source['video']))
        try:
            if not cap.isOpened():raise ValueError('Cannot open original review video')
            fps=float(cap.get(cv2.CAP_PROP_FPS));width,height=int(cap.get(3)),int(cap.get(4));available=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not math.isfinite(fps) or fps<=0 or min(width,height)<2:raise ValueError('Invalid review video geometry/FPS')
            if available<source['start_frame']+source['count']:raise ValueError('Source window exceeds decoded video metadata')
            if source.get('fps') is not None and not math.isclose(float(source['fps']),fps,abs_tol=.001,rel_tol=0):raise ValueError('Review plan FPS differs')
            source.update(source_fps=fps,width=width,height=height)
        finally:cap.release()
    output.mkdir(parents=True);(output/'media').mkdir();(output/'frames').mkdir()
    public_sources=[];image_records={};context_map={};media_hashes={}
    for sid,source in sources.items():
        fps=source['source_fps'];start=source['start_frame'];count=source['count'];end=start+count
        needed=set()
        for sample in samples:
            if sample['source_id']!=sid:continue
            n=sample['source_frame'];delta=max(1,round(.5*fps));neighbours=[]
            for candidate in (max(start,n-delta),min(end-1,n+delta)):
                if candidate!=n and candidate not in neighbours:neighbours.append(candidate)
            context_map[sample['id']]=neighbours;needed.update([n,*neighbours])
        scale=min(1.,960/source['width']);size=tuple(max(2,round(v*scale/2)*2) for v in (source['width'],source['height']))
        media=f'media/{sid}.webm';cap=cv2.VideoCapture(str(source['video']));cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        writer=cv2.VideoWriter(str(output/media),cv2.VideoWriter_fourcc(*'VP80'),fps,size)
        if not writer.isOpened():cap.release();raise OSError('VP8 writer unavailable')
        try:
            for n in range(start,end):
                ok,image=cap.read()
                if not ok:raise ValueError('Source ended during blinded export')
                if image.shape[:2]!=(source['height'],source['width']):raise ValueError('Source shape changed')
                writer.write(cv2.resize(image,size,interpolation=cv2.INTER_AREA))
                if n in needed:
                    filename=f'frames/{sid}_f{n:07}.png'
                    if not cv2.imwrite(str(output/filename),image):raise OSError('Could not save original review frame')
                    image_records[(sid,n)]=dict(image=filename,image_sha256=digest(output/filename),source_frame=n,time_seconds=n/fps)
        finally:cap.release();writer.release()
        check=cv2.VideoCapture(str(output/media))
        try:
            decoded=sum(1 for _ in iter(check.grab,False));encoded_fps=check.get(cv2.CAP_PROP_FPS)
        finally:check.release()
        if decoded!=count or not math.isclose(encoded_fps,fps,abs_tol=.001,rel_tol=0):raise ValueError('Review media timeline differs')
        media_hashes[media]=digest(output/media)
        public_sources.append(dict(id=sid,source_sha256=source['source_sha256'],source_fps=fps,start_frame=start,count=count,width=source['width'],height=source['height'],video=media,video_sha256=media_hashes[media],team_labels=source['team_labels']))
    public_samples=[]
    for sample in samples:
        source=sources[sample['source_id']];frame=sample['source_frame'];record=image_records[(source['id'],frame)]
        # Do not expose stratum/reason, tracker IDs, predictions or owners before locking.
        public_samples.append(dict(id=sample['id'],source_id=source['id'],source_frame=frame,time_seconds=frame/source['source_fps'],clip_time_seconds=(frame-source['start_frame'])/source['source_fps'],width=source['width'],height=source['height'],image=record['image'],image_sha256=record['image_sha256'],context=[image_records[(source['id'],n)] for n in context_map[sample['id']]]))
    manifest=dict(schema='blind_control_review021',version=1,title=plan.get('title','مراجعة السيطرة المرئية على الكرة'),plan_sha256=digest(plan_file),selection_policy=plan.get('selection_policy','Fixed source-bound samples; accuracy claims require the sampling design to be reported.'),sources=public_sources,samples=public_samples,counts=dict(sources=len(sources),samples=len(samples)),has_model_reveal=reveal_data is not None,categories=list(CATEGORIES),label_definition='Visible physical control at the sampled current frame, not official team possession. Keeper hands is outside foot-control accuracy; unclear is never ball absence.',ground_truth_predictions_used=False)
    write_new(output/'manifest.json',manifest)
    manifest_sha=digest(output/'manifest.json');(output/'manifest.sha256').write_text(manifest_sha+'\n',encoding='ascii')
    if reveal_data is not None:
        # Same folder is a review aid, not a security boundary; UI fetches only after lock.
        reveal_data=dict(reveal_data,review_manifest_sha256=manifest_sha)
        write_new(output/'model_reveal.json',reveal_data)
    for name in ('index.html','review.js','style.css'):shutil.copyfile(ASSETS/name,output/name)
    # Input paths/selection strata are audit data and are deliberately not fetched by UI.
    write_new(output/'selection_audit.json',dict(plan_sha256=digest(plan_file),selection_policy=manifest['selection_policy'],samples=[dict(id=row['id'],source_id=row['source_id'],source_frame=row['source_frame'],stratum=row.get('stratum','unspecified')) for row in samples],model_reveal_supplied=reveal is not None))
    for source in sources.values():
        if digest(source['video'])!=source['source_sha256']:raise ValueError('Review source changed during packaging')
    audit=dict(schema='control_review_build021',review_manifest_sha256=manifest_sha,plan_sha256=digest(plan_file),source_sha256={sid:s['source_sha256'] for sid,s in sources.items()},sample_count=len(samples),strata=dict(Counter(s.get('stratum','unspecified') for s in samples)),media_sha256=media_hashes,script_sha256=digest(Path(__file__)),assets_sha256={n:digest(output/n) for n in ('index.html','review.js','style.css')},model_predictions_in_public_manifest=False,images_are_original_unannotated_pixels=True,inference_performed=False,limits='Reviewer independence must be declared honestly. Model-based or stratified sampling is not uniform global accuracy. Adjacent original frames aid annotation but cannot invent an owner when the current frame is unclear.')
    write_new(output/'build_manifest.json',audit)
    print(json.dumps(dict(output=str(output),samples=len(samples),sources=len(sources),review_manifest_sha256=manifest_sha),ensure_ascii=False),flush=True)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',dest='plan_file',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--reveal',type=Path)
    build(**vars(parser.parse_args()))

if __name__=='__main__':main()
