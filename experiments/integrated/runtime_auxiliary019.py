"""Infer only019 recovery over a hash-bound cached007+010 baseline.

The original detector stream is never rerun. This is important for legacy
fixtures whose historical person context was not exported. Timing describes
source decoding, measured people and auxiliary inference only, never a combined
or real-time007+010+019 pipeline. No labels/reference positions are read.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import time

import cv2
import pandas as pd

from experiments.integrated.evaluate_context_019 import (
    DEFAULT_MODEL_HASHES, _load_run, digest, integer, read_json, validate_table, write_new,
)
from vision.validation import validate_cache

ROOT=Path(__file__).resolve().parents[2]
DETECTOR_SHA='8efd03d1dcce5772d578b94ea0ac3e9c1227abb4e11ec9c74324c32bc7ece4c5'
SOURCE_MANIFEST_SHA='5dbd7b917d5168b12d406a12f3462fc1531a98834e2ad265e59dc91d00fd203d'
PERSON_MODEL=ROOT/'models/yolov8m.pt'
PERSON_SHA='5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5'


def _make_auxiliary(checkpoint):
    # Local CUDA wheels must precede imports of Torch/Ultralytics.
    from experiments.ball import run_ball_pilot as runtime
    runtime.choose_device()
    from vision.ball_additional_recovery import AdditionalBallRecovery
    return AdditionalBallRecovery(checkpoint,imgsz=960,recover_closeups=True)


def _make_person_detector(model):
    from experiments.ball import run_ball_pilot as runtime
    runtime.choose_device()
    detector=runtime.YOLO(str(model))
    if len(detector.names)!=80 or detector.names.get(0)!='person' or detector.names.get(32)!='sports ball':
        raise ValueError('Person context requires the pinned COCO80 model')
    return detector


def _verify_checkpoint(checkpoint):
    checkpoint=Path(checkpoint).resolve()
    if not checkpoint.is_file() or digest(checkpoint)!=DETECTOR_SHA:
        raise ValueError('Additional checkpoint is not the completed019 best')
    record_path=checkpoint.parents[2]/'trained_checkpoint.json'
    record=read_json(record_path)
    if (record.get('sha256')!=DETECTOR_SHA or record.get('manifest_sha256')!=SOURCE_MANIFEST_SHA
            or (record_path.parent/record['checkpoint']).resolve()!=checkpoint):
        raise ValueError('Additional checkpoint completion metadata differs')
    return record_path


def _people_cache(players,source,metadata):
    players=Path(players).resolve()
    summary_file=players.with_name('summary.json');summary=read_json(summary_file)
    if summary.get('source_sha256')!=metadata['source_sha256']:
        raise ValueError('Measured people source hash differs')
    validate_cache(summary,source,metadata['source_start_frame'],metadata['processed_frames'])
    table=pd.read_csv(players)
    needed={'source_frame','x1','y1','x2','y2'}
    if not needed.issubset(table.columns):raise ValueError('Measured people need frame and box geometry')
    start=metadata['source_start_frame'];stop=start+metadata['processed_frames'];groups={}
    for row in table.to_dict('records'):
        n=integer(row['source_frame'],'person source_frame')
        if not start<=n<stop:continue
        box=[float(row[k]) for k in ('x1','y1','x2','y2')]
        if (not all(math.isfinite(v) for v in box) or box[2]<=box[0] or box[3]<=box[1]):
            raise ValueError('Measured person box must be finite and positive')
        groups.setdefault(n,[]).append(box)
    descriptor=dict(mode='cached_measured_people',tracks=str(players),tracks_sha256=digest(players),
        summary=str(summary_file),summary_sha256=digest(summary_file),source_sha256=metadata['source_sha256'])
    return groups,descriptor,{str(players):digest(players),str(summary_file):digest(summary_file)}


def _csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);header=reader.fieldnames;rows=list(reader)
    if not header or len(header)!=len(set(header)) or any(None in row or None in row.values() for row in rows):
        raise ValueError('Malformed or duplicate-header baseline CSV')
    return list(header),rows


def _current_measurement(engine,frame,result):
    info=engine.last;record=info.get('measurement')
    if (not info.get('added') or info.get('source_frame')!=frame or not record
            or record.get('source_frame')!=frame or record.get('emitted_at_frame')!=frame):
        raise ValueError('Additional output lacks a current measured source record')
    measured=record.get('observation',{})
    if measured.get('state')!='observed' or result.get('origin')!='additional_recovery_019':
        raise ValueError('Additional output must be a measured019 observation')
    for key in ('x','y','confidence'):
        value=float(result[key])
        if not math.isfinite(value) or value!=float(measured[key]):
            raise ValueError('Additional output differs from its current measurement')
    if result.get('bbox')!=measured.get('bbox'):
        raise ValueError('Additional box differs from its current measurement')
    return record


def _write_overlay(path,header,original,results,fps):
    new_header=list(header)
    for key in ('time_seconds','confidence','origin'):
        if key not in new_header:new_header.append(key)
    rows=[]
    for old in original:
        row=dict(old);frame=integer(old['source_frame'],'source_frame')
        row.setdefault('time_seconds',repr(frame/fps))
        if frame in results:
            if old['state']=='observed':raise AssertionError('An existing measurement cannot be replaced')
            result=results[frame]
            row.update(state='observed',x=repr(float(result['x'])),y=repr(float(result['y'])),
                confidence=repr(float(result['confidence'])),origin='additional_recovery_019')
            if 'model_disagreement' in header:row['model_disagreement']='False'
            if 'candidate_count' in header:row['candidate_count']=str(max(2,int(row['candidate_count'])))
        rows.append(row)
    with Path(path).open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=new_header,restval='');writer.writeheader();writer.writerows(rows)
    _,written=_csv_rows(path)
    for old,new in zip(original,written):
        if old['state']=='observed' and any(old[key]!=new[key] for key in header):
            raise AssertionError('An original observed CSV field changed')
    return 'time_seconds' not in header


def run(baseline,checkpoint,output,players=None,detect_people=True):
    baseline,checkpoint,output=map(lambda x:Path(x).resolve(),(baseline,checkpoint,output))
    if output.exists():raise FileExistsError('Preserve previous actual auxiliary inference')
    if not isinstance(detect_people,bool):raise ValueError('detect_people must be boolean')
    before,old_summary,metadata=_load_run(baseline,allow_missing_timestamps=True)
    if any(old_summary.get(key)!=value for key,value in DEFAULT_MODEL_HASHES.items()):
        raise ValueError('Baseline must be the accepted007+010 pair')
    if old_summary.get('patch_recovery') or old_summary.get('auxiliary_models'):
        raise ValueError('Baseline must not contain experimental additions')
    completion_path=_verify_checkpoint(checkpoint)
    source=Path(metadata['source']);start=metadata['source_start_frame'];count=metadata['processed_frames'];fps=metadata['source_fps']
    tracked=players or old_summary.get('cached_players_csv')
    hashes={metadata[key]:metadata[sha] for key,sha in [('source','source_sha256'),('summary','summary_sha256'),('tracks','tracks_sha256')]}
    hashes[str(checkpoint)]=digest(checkpoint);hashes[str(completion_path)]=digest(completion_path)
    for row in metadata['models'].values():hashes[row['path']]=row['sha256']
    groups={};person_model=None
    if tracked:
        groups,people_descriptor,people_hashes=_people_cache(tracked,source,metadata);hashes.update(people_hashes)
    elif detect_people:
        person_model=Path(PERSON_MODEL).resolve()
        if not person_model.is_file() or digest(person_model)!=PERSON_SHA:
            raise ValueError('Pinned local COCO person checkpoint unavailable')
        hashes[str(person_model)]=PERSON_SHA
        people_descriptor=dict(mode='current_person_inference',model=str(person_model),model_sha256=PERSON_SHA,
            classes=[0],confidence=.2,imgsz=1280,source_sha256=metadata['source_sha256'],
            limits='New measured person context for019 only; historical baseline decisions remain unchanged.')
    else:
        people_descriptor=dict(mode='no_person_context_explicit',source_sha256=metadata['source_sha256'],
            limits='No measured people supplied. This does not reproduce historical hidden person inference.')
    cuts=old_summary.get('scene_cuts',[])
    if any(type(n) is not int or not start<=n<start+count for n in cuts):raise ValueError('Invalid baseline scene-cut frames')
    header,literal=_csv_rows(baseline/'ball_tracks.csv')
    if [integer(r['source_frame'],'source_frame') for r in literal]!=before.source_frame.tolist():raise ValueError('Baseline CSV timeline changed')
    cap=cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():raise ValueError('Cannot open source video')
        actual_fps=float(cap.get(cv2.CAP_PROP_FPS));available=float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(actual_fps) or not math.isclose(actual_fps,fps,abs_tol=.001,rel_tol=0):
            raise ValueError('Decoded source FPS differs from baseline')
        if not math.isfinite(available) or available<start+count:raise ValueError('Source does not cover baseline window')
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,start):raise ValueError('Cannot seek source baseline window')
        output.mkdir(parents=True)
        write_new(output/'experiment.json',dict(schema='actual_auxiliary019_over_cached_baseline',
            baseline=metadata,auxiliary_checkpoint=str(checkpoint),auxiliary_sha256=DETECTOR_SHA,
            detector_completion_sha256=digest(completion_path),people_context=people_descriptor,
            input_sha256=hashes,script_sha256=digest(Path(__file__)),
            input_scope='Only decoded current source pixels and measured person boxes; no labels/reference positions.',
            baseline_inference_performed=False,auxiliary_inference_performed=True,production_enabled=False))
        engine=_make_auxiliary(checkpoint)
        person_detector=_make_person_detector(person_model) if person_model else None
        results={};people_records=[];started=time.perf_counter()
        for old in before.to_dict('records'):
            n=int(old['source_frame']);ok,image=cap.read()
            if not ok:raise ValueError(f'Source ended at frame{n}')
            boxes=groups.get(n,[])
            if person_detector is not None:
                detected=person_detector.predict(image,classes=[0],conf=.2,imgsz=1280,device=0,verbose=False)[0].boxes
                boxes=[[float(v) for v in box] for box in detected.xyxy.cpu().tolist()]
            if any(len(box)!=4 or not all(math.isfinite(v) for v in box) or box[2]<=box[0] or box[3]<=box[1] for box in boxes):
                raise ValueError('Person context contains invalid measured geometry')
            people_records.append(dict(source_frame=n,bboxes=boxes))
            result=engine.update(n,old,image,boxes,cut=n in cuts)
            if old['state']!='observed' and result.get('state')=='observed':
                _current_measurement(engine,n,result);results[n]=dict(result)
            if (n-start+1)%100==0:print('actual auxiliary',n-start+1,'/',count,flush=True)
        elapsed=time.perf_counter()-started
    finally:
        cap.release()
    for filename,expected in hashes.items():
        if digest(filename)!=expected:raise ValueError(f'Input changed during actual auxiliary inference: {filename}')
    legacy_time=_write_overlay(output/'ball_tracks.csv',header,literal,results,fps)
    after=pd.read_csv(output/'ball_tracks.csv');validate_table(after,start=start,count=count,fps=fps)
    write_new(output/'auxiliary_measurements.json',engine.measurements)
    people_payload=dict(source_sha256=metadata['source_sha256'],source_start_frame=start,processed_frames=count,
        descriptor=people_descriptor,records=people_records)
    write_new(output/'people_context.json',people_payload)
    auxiliary_models=[dict(model=str(checkpoint),sha256=DETECTOR_SHA,role='additional_ball_recovery019')]
    if person_model:auxiliary_models.append(dict(model=str(person_model),sha256=PERSON_SHA,role='actual_auxiliary_person_context'))
    summary=copy.deepcopy(old_summary)
    prior_times={key:summary.pop(key) for key in ('wall_seconds','processing_fps','fusion_inference_frames') if key in summary}
    summary.update(state_counts=after.state.value_counts().to_dict(),auxiliary_models=auxiliary_models,
        additional_recovery=engine.metadata(),auxiliary_person_context=people_descriptor,
        auxiliary_added_frames=sorted(results),auxiliary_addition_count=len(results),
        baseline_observed_outputs_unchanged=True,baseline_observed_csv_fields_preserved=True,
        cached_baseline_with_actual_auxiliary_inference=True,cached_comparison_only=True,
        baseline_inference_performed=False,auxiliary_inference_performed=True,production_enabled=False,
        baseline_runtime_metadata=prior_times,source_timestamps_added_for_legacy_csv=legacy_time,
        timing=dict(status='cached_baseline_with_actual_auxiliary_inference',
            auxiliary_stage_wall_seconds=round(elapsed,6),combined_wall_seconds=None,combined_processing_fps=None,
            includes='Source decoding, measured-person acquisition and019auxiliary inference; excludes model initialization, cached007+010 inference and artifact serialization.'),
        actual_auxiliary_provenance=dict(baseline_summary_sha256=metadata['summary_sha256'],
            baseline_tracks_sha256=metadata['tracks_sha256'],source_sha256=metadata['source_sha256'],
            detector_completion_sha256=digest(completion_path),people_context_sha256=digest(output/'people_context.json'),
            auxiliary_measurements_sha256=digest(output/'auxiliary_measurements.json'),script_sha256=digest(Path(__file__))),
        limits='Cached accepted007+010 observations remain unchanged; only current measured019 additions are inferred. New person context does not reconstruct historical baseline inference. No integrated FPS, official possession, or global accuracy claim.')
    write_new(output/'summary.json',summary)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--players',type=Path);parser.add_argument('--no-detect-people',action='store_true')
    args=vars(parser.parse_args(argv));args['detect_people']=not args.pop('no_detect_people')
    result=run(**args);print(json.dumps(dict(auxiliary_added_frames=result['auxiliary_added_frames'],timing=result['timing'],production_enabled=False)))

if __name__=='__main__':main()
