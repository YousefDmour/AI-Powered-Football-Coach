"""Frozen optional020 teacher on eleven existing007+010 small-white raw caches.

Freeze policy before score; compare reads labels only AFTER all score jobs exit.
No training, threshold tuning, primary/recovery YOLO inference, or defaults edit.
"""
import argparse
import copy
import csv
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

from experiments.integrated import calibrate_teacher_020 as teacher
from experiments.integrated import active_patch_019 as active
from experiments.integrated.evaluate_context_019 import compare_case,validate_table
from experiments.integrated.scored_ball_recovery_018 import ScoredBallRecovery
from vision.airborne_recovery import small_white_ball
from vision.ball_tracking import valid_ball

ROOT=teacher.ROOT
OUTPUT=ROOT/'outputs/vision/teacher_020'
PROTOCOL=OUTPUT/'protocol.json'
EVALUATION=ROOT/'outputs/vision/context_019/evaluation_plan.json'
POLICY=dict(variant='optional_one_percent',teacher_threshold=.25,teacher_gates=teacher.GATES,
    proposal_scope='EXACT frozen007+010 caches; current small_white_ball AND NOT valid_ball',
    minimum_raw_confidence=.1,minimum_stronger_raw_confidence=.2,minimum_pair_iou=.4,
    maximum_pair_center_distance=8,confirmation_frames=3,maximum_source_step=85,
    appearance_ambiguity_margin=.05,preserve_all_baseline_observations=True,
    interpolation=False,output_position='Original stronger raw007/010 candidate only; teacher never supplies output position')


def freeze():
    if PROTOCOL.exists():raise FileExistsError('Frozen020 target protocol preserved')
    complement=teacher.read_json(teacher.OUTPUT/'complementarity.json')
    result=teacher.read_json(teacher.OUTPUT/'result.json')
    optional=result['points']['one_percent']
    if (not complement['proceed_to_frozen_optional_target_trial'] or complement['teacher_only']<5
            or optional['threshold']!=.25 or not optional['qualified'] or result['points']['strict']['qualified']):
        raise ValueError('020 complementarity/optional-only qualification gate failed')
    protocol=active.load_protocol(active.PROTOCOL)
    if len(protocol['inputs'])!=11 or set(protocol['inputs'])!=set(active.RAW_CASES) or '196' in protocol['inputs']:
        raise ValueError('Exactly eleven frozen existing caches required;196 excluded')
    inputs={}
    for name in protocol['evaluation_order']:
        entry=protocol['inputs'][name]
        cache,_,_,_=active._bound_input(entry['raw'],protocol)
        count=sum(sum(c['confidence']>=.1 for c in row['first']+row['second']) for row in cache['records'])
        inputs[name]=dict(entry,expected_teacher_rois=count)
    policy=dict(schema='optional_coco_teacher020_target_policy',policy=POLICY,
        script_sha256=teacher.digest(Path(__file__)),teacher_code_sha256=teacher.digest(Path(teacher.__file__)),
        association_code_sha256=teacher.digest(ROOT/'experiments/integrated/scored_ball_recovery_018.py'),
        teacher_path=str(teacher.TEACHER.resolve()),teacher_sha256=teacher.digest(teacher.TEACHER),
        component_plan_sha256=teacher.digest(teacher.OUTPUT/'plan.json'),
        component_result_sha256=teacher.digest(teacher.OUTPUT/'result.json'),
        complementarity_sha256=teacher.digest(teacher.OUTPUT/'complementarity.json'),
        complementarity=complement,selected_validation_metrics=optional,
        active_protocol=str(active.PROTOCOL),active_protocol_sha256=teacher.digest(active.PROTOCOL),
        evaluation_plan=str(EVALUATION),evaluation_plan_sha256=teacher.digest(EVALUATION),
        case_order=protocol['evaluation_order'],inputs=inputs,
        expected_teacher_rois=sum(r['expected_teacher_rois'] for r in inputs.values()),
        strict020_rejected=True,frozen_before_target_inference=True,production_enabled=False,
        limits='Known development/regression cases only. Optional point allows2/603game9 negative FP; actual target safety is unproven. Never tune thresholds against target results.')
    teacher.write_json(PROTOCOL,policy)
    print('FROZEN020',dict(cases=policy['case_order'],rois=policy['expected_teacher_rois'],protocol_sha256=teacher.digest(PROTOCOL)),flush=True)
    return policy


def load_policy():
    policy=teacher.read_json(PROTOCOL)
    if policy['policy']!=POLICY or policy['script_sha256']!=teacher.digest(Path(__file__)):
        raise ValueError('Frozen020 target code or gates changed')
    for file,key in [(Path(teacher.__file__),'teacher_code_sha256'),(teacher.TEACHER,'teacher_sha256'),
                     (ROOT/'experiments/integrated/scored_ball_recovery_018.py','association_code_sha256'),
                     (teacher.OUTPUT/'plan.json','component_plan_sha256'),(teacher.OUTPUT/'result.json','component_result_sha256'),
                     (teacher.OUTPUT/'complementarity.json','complementarity_sha256'),
                     (Path(policy['active_protocol']),'active_protocol_sha256'),(Path(policy['evaluation_plan']),'evaluation_plan_sha256')]:
        if teacher.digest(file)!=policy[key]:raise ValueError('Frozen020 dependency changed: '+str(file))
    active_protocol=active.load_protocol(policy['active_protocol'])
    if set(policy['inputs'])!=set(active_protocol['inputs']) or len(policy['inputs'])!=11 or '196' in policy['inputs']:
        raise ValueError('020 target case list changed')
    return policy,active_protocol


def score_all():
    policy,active_protocol=load_policy()
    if (OUTPUT/'scoring_complete.json').exists():raise FileExistsError('Previous020 target scoring preserved')
    if any((OUTPUT/name/'scored.json').exists() for name in policy['case_order']):
        raise FileExistsError('Partial020 scoring preserved; inspect before resuming')
    from experiments.ball import run_ball_pilot as runtime
    detector=runtime.YOLO(str(teacher.TEACHER))
    if len(detector.names)!=80 or detector.names.get(0)!='person' or detector.names.get(32)!='sports ball':
        raise ValueError('Require frozen COCO sports-ball32 teacher')
    device=runtime.choose_device();total=0;cases=[]
    for name in policy['case_order']:
        entry=policy['inputs'][name];cache,_,_,_=active._bound_input(entry['raw'],active_protocol)
        records=copy.deepcopy(cache['records']);pixels=[];origins=[];references=[]
        cap=cv2.VideoCapture(cache['source']);cap.set(cv2.CAP_PROP_POS_FRAMES,cache['source_start_frame'])
        started=time.perf_counter()
        try:
            for row in records:
                ok,image=cap.read()
                if not ok:raise ValueError('Current source ended during020 scoring')
                for stream in ('first','second'):
                    for j,candidate in enumerate(row[stream]):
                        candidate['appearance_score']=0.
                        if candidate['confidence']<.1:continue
                        if not small_white_ball(image,candidate['bbox']) or valid_ball(image,candidate['bbox']):
                            raise ValueError('Current pixels disagree with frozen small-white cache scope')
                        roi,origin=teacher.roi(image,candidate['bbox'])
                        pixels.append(roi);origins.append(origin)
                        references.append((row,stream,j,image.shape[:2]))
        finally:cap.release()
        if len(pixels)!=entry['expected_teacher_rois']:
            raise ValueError('Teacher candidate budget differs from pre-inference freeze')
        evidence=[]
        for offset in range(0,len(pixels),8):
            batch=pixels[offset:offset+8]
            prediction=detector.predict(batch,classes=[32],conf=.05,imgsz=640,batch=8,device=device,
                half=False,augment=False,max_det=100,save=False,verbose=False)
            if len(prediction)!=len(batch):raise ValueError('Wrong teacher result batch length')
            for j,predicted in enumerate(prediction):
                index=offset+j;row,stream,position,shape=references[index];candidate=row[stream][position]
                left,top=origins[index];score=0.;proposals=[]
                for box,confidence,cls in zip(predicted.boxes.xyxy.cpu().tolist(),predicted.boxes.conf.cpu().tolist(),predicted.boxes.cls.cpu().tolist()):
                    if int(cls)!=32:raise ValueError('Non-ball teacher result')
                    mapped=[box[0]+left,box[1]+top,box[2]+left,box[3]+top]
                    matched=teacher.gate(candidate['bbox'],mapped,shape)
                    if matched:score=max(score,float(confidence))
                    proposals.append(dict(source_bbox=mapped,confidence=float(confidence),matched=matched,
                        candidate_iou=teacher.iou(candidate['bbox'],mapped),candidate_center_distance=teacher.math.dist(teacher.center(candidate['bbox']),teacher.center(mapped))))
                candidate['appearance_score']=score
                evidence.append(dict(source_frame=row['source_frame'],stream=stream,candidate_index=position,
                    roi_origin=[left,top],roi_sha256=teacher.hashlib.sha256(pixels[index].tobytes()).hexdigest(),score=score,teacher_proposals=proposals))
        active._bound_input(entry['raw'],active_protocol)
        total+=len(pixels)
        scored=dict(cache,records=records,raw_cache=entry['raw'],raw_cache_sha256=entry['raw_sha256'],
            teacher_evidence=evidence,teacher_sha256=policy['teacher_sha256'],teacher_threshold=.25,
            policy=POLICY,target_protocol=str(PROTOCOL),target_protocol_sha256=teacher.digest(PROTOCOL),
            teacher_rois=len(pixels),wall_seconds=time.perf_counter()-started,no_gt_read_for_scoring=True)
        teacher.write_json(OUTPUT/name/'scored.json',scored)
        cases.append(dict(case=name,teacher_rois=len(pixels),scored_sha256=teacher.digest(OUTPUT/name/'scored.json'),
            candidates_at_threshold=sum(e['score']>=.25 for e in evidence),wall_seconds=scored['wall_seconds']))
        print('SCORED020',cases[-1],flush=True)
    if total!=policy['expected_teacher_rois']:raise ValueError('Total020 ROI budget differs')
    complete=dict(cases=cases,total_teacher_rois=total,protocol_sha256=teacher.digest(PROTOCOL),
        gpu_scoring_complete=True,no_gt_read_for_scoring=True,production_enabled=False)
    teacher.write_json(OUTPUT/'scoring_complete.json',complete)
    return complete


def apply_case(name,policy,active_protocol):
    scored_path=OUTPUT/name/'scored.json';scored=teacher.read_json(scored_path)
    if scored['target_protocol_sha256']!=teacher.digest(PROTOCOL) or scored['policy']!=POLICY:
        raise ValueError('Scored020 policy binding changed')
    raw,before,summary,metadata=active._bound_input(policy['inputs'][name]['raw'],active_protocol)
    if scored['raw_cache_sha256']!=teacher.digest(policy['inputs'][name]['raw']):raise ValueError('Raw cache changed')
    tracker=ScoredBallRecovery(.25);recoveries={};diagnostics=[]
    for original,unscored,row in zip(before.to_dict('records'),raw['records'],scored['records']):
        for key in ('source_frame','cut','people'):
            if row[key]!=unscored[key]:raise ValueError('Raw source-frame metadata changed')
        for key in ('first','second'):
            if [{k:v for k,v in c.items() if k!='appearance_score'} for c in row[key]]!=unscored[key]:
                raise ValueError('Teacher changed measured proposal')
        result=tracker.update(row['source_frame'],row['first'],row['second'],cut=row['cut'])
        added=original['state']!='observed' and result['state']=='observed'
        if added:recoveries[row['source_frame']]=result
        diagnostics.append(dict(source_frame=row['source_frame'],added=added,**tracker.last))
    if len(scored['records'])!=len(before):raise ValueError('Scored timeline length differs')
    with Path(raw['baseline_tracks']).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);header=list(reader.fieldnames);rows=list(reader)
    if 'time_seconds' not in header:header.append('time_seconds')
    for row in rows:
        frame=int(row['source_frame']);row.setdefault('time_seconds',str(frame/raw['source_fps']))
        if frame not in recoveries:continue
        result=recoveries[frame]
        row.update(state='observed',x=repr(result['x']),y=repr(result['y']),confidence=repr(result['confidence']),origin='optional_coco_teacher020')
        if 'model_disagreement' in header:row['model_disagreement']='False'
        if 'candidate_count' in header:row['candidate_count']=str(max(2,int(float(row.get('candidate_count') or 0))))
    destination=OUTPUT/name/'trial'
    if destination.exists():raise FileExistsError('Previous020 trial preserved')
    destination.mkdir(parents=True)
    with (destination/'ball_tracks.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=header);writer.writeheader();writer.writerows(rows)
    after=pd.read_csv(destination/'ball_tracks.csv');validate_table(after,start=raw['source_start_frame'],count=raw['processed_frames'],fps=raw['source_fps'])
    observed=before.state.eq('observed')
    pd.testing.assert_frame_equal(before.loc[observed].reset_index(drop=True),after.loc[observed,before.columns].reset_index(drop=True),check_dtype=False,check_exact=True)
    summary=copy.deepcopy(summary);old_timing={key:summary.pop(key) for key in ('wall_seconds','processing_fps') if key in summary}
    summary.update(state_counts=after.state.value_counts().to_dict(),teacher_added_frames=sorted(recoveries),
        teacher_recovery=dict(schema='optional_coco_teacher020',threshold=.25,teacher_sha256=policy['teacher_sha256'],policy=POLICY),
        teacher_provenance=dict(protocol_sha256=teacher.digest(PROTOCOL),scored_sha256=teacher.digest(scored_path),baseline_tracks_sha256=metadata['tracks_sha256']),
        baseline_runtime_metadata=old_timing,timing=dict(status='cached_experiment_not_integrated_runtime',combined_wall_seconds=None,combined_processing_fps=None),
        cached_comparison_only=True,production_enabled=False)
    teacher.write_json(destination/'summary.json',summary);teacher.write_json(destination/'diagnostics.json',diagnostics)
    return summary


def compare_all():
    policy,active_protocol=load_policy()
    complete=teacher.read_json(OUTPUT/'scoring_complete.json')
    if complete['protocol_sha256']!=teacher.digest(PROTOCOL):raise ValueError('Scoring completion changed')
    reports=[]
    for case in complete['cases']:
        name=case['case']
        if teacher.digest(OUTPUT/name/'scored.json')!=case['scored_sha256']:raise ValueError('Scored result changed')
        summary=apply_case(name,policy,active_protocol)
        report=compare_case(policy['evaluation_plan'],name,OUTPUT/name/'trial',mode='additive',output=OUTPUT/name/'comparison.json')
        reports.append(dict(case=name,added_frames=summary['teacher_added_frames'],correct_gain=report['correct_gain'],
            new_wrong_frames=report['new_wrong_frames'],new_absence_false_frames=report['new_absence_false_frames'],
            unscored_addition_frames=report['unscored_addition_frames'],lost_baseline_correct_frames=report['lost_baseline_correct_frames'],
            baseline_observed_outputs_unchanged=report['baseline_observed_outputs_unchanged'],passed=report['passed'],scores=report['scores']))
        print('COMPARED020',reports[-1],flush=True)
    result=dict(cases=reports,total_correct_gain=sum(r['correct_gain'] for r in reports),
        total_new_wrong=sum(len(r['new_wrong_frames']) for r in reports),
        total_new_reviewed_absence_false=sum(len(r['new_absence_false_frames']) for r in reports),
        total_unscored_additions=sum(len(r['unscored_addition_frames']) for r in reports),
        all_baseline_observations_preserved=all(r['baseline_observed_outputs_unchanged'] for r in reports),
        all_cases_passed=all(r['passed'] for r in reports),protocol_sha256=teacher.digest(PROTOCOL),
        thresholds_tuned_after_targets=False,production_enabled=False)
    teacher.write_json(OUTPUT/'result.json',result)
    print('RESULT020',result,flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['freeze','score','compare'])
    args=parser.parse_args();cv2.setNumThreads(2)
    {'freeze':freeze,'score':score_all,'compare':compare_all}[args.command]()
