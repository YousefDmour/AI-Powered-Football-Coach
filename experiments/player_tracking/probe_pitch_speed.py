"""Frozen 640px binary-mask optimization probe; no production changes.

HSV thresholding stays at source resolution. Only binary-mask closing and
components run at <=640px width, then the convex hull maps back to source pixels.
"""
from experiments.ball import run_ball_pilot as p
from experiments.player_tracking.score_candidates import references
from vision.person_pitch import POLICY,filter_people,_bbox
from vision.player_tracking_metrics import evaluate
from vision.evaluate_tracking import evaluate as sparse_evaluate

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import time,statistics,math

ROOT=p.ROOT/'outputs/vision/player_tracking_015'
FROZEN=ROOT/'pitch_probe_connected'
OUTPUT=ROOT/'pitch_probe_speed'
MAX_WIDTH=640
CASES=(('provider',187,300),('reserved',149,200),('fresh',116,200))


def region640(frame):
    height,width=frame.shape[:2]
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    raw=cv2.inRange(hsv,np.array(POLICY['hsv_lower'],np.uint8),np.array(POLICY['hsv_upper'],np.uint8))
    fraction=cv2.countNonZero(raw)/raw.size
    sw=min(width,MAX_WIDTH);sh=max(1,round(height*sw/width))
    small=cv2.resize(raw,(sw,sh),interpolation=cv2.INTER_NEAREST)
    diameter=max(3,round(sh*POLICY['closing_ellipse_image_height_fraction']))
    if diameter%2==0:diameter+=1
    closed=cv2.morphologyEx(small,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(diameter,diameter)))
    count,labels,stats,_=cv2.connectedComponentsWithStats(closed,connectivity=8)
    ids=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=small.size*POLICY['minimum_substantial_component_frame_fraction']]
    bypass=fraction<POLICY['minimum_total_raw_grass_frame_fraction'] or not ids
    info=dict(bypass=bypass,raw_green_fraction=fraction,component_count=len(ids),
              mask_width=sw,mask_height=sh,closing_kernel_diameter=diameter)
    if bypass:return None,info
    retained=np.uint8(np.isin(labels,ids))*255
    contours,_=cv2.findContours(retained,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    hull=cv2.convexHull(np.concatenate(contours)).astype(np.float32)
    hull[:,:,0]*=width/sw;hull[:,:,1]*=height/sh
    return hull,info


def accept(rows,hull):
    kept=[];rejected=[]
    for index,row in rows.iterrows():
        x1,y1,x2,y2=_bbox(row)
        retained=hull is None or cv2.pointPolygonTest(hull,((x1+x2)/2,y2),True)>=-(y2-y1)*POLICY['maximum_outside_bottom_center_height_fraction']
        (kept if retained else rejected).append(index)
    return kept,rejected


def timing(values):
    return dict(count=len(values),mean_ms=statistics.mean(values),median_ms=statistics.median(values),
                p95_ms=sorted(values)[math.ceil(.95*len(values))-1])


def main():
    cv2.setNumThreads(2)
    if OUTPUT.exists():raise FileExistsError(f'Existing experiment is preserved: {OUTPUT}')
    OUTPUT.mkdir()
    p.write_json(OUTPUT/'plan.json',dict(maximum_mask_width=MAX_WIDTH,policy=POLICY,
        script_sha256=p.digest(Path(__file__)),production_helper_sha256=p.digest(p.ROOT/'vision/person_pitch.py'),
        frozen_probe_plan_sha256=p.digest(FROZEN/'plan.json'),
        inference='Full-resolution HSV and raw green fraction. INTER_NEAREST downsample binary grass mask to maximum640px width; '
                  'same relative closing/component thresholds at reduced shape. Convex hull coordinates float32 scaled by actual source/reduced width and height ratios. '
                  'Same quarter-box-height outside allowance. No production changes and no label-guided parameter tuning.',
        timing='Paired first100providerframes, OpenCV2threads; original filter_people versus reduced mask plus cached row-application overhead. '
               'Decode is excluded. Additional highres row application excluded from reduced timing. '
               'No end-to-end realtime throughput claim.'))
    report=dict(production_changed=False,cases={},supplementary={},all_row_decisions_identical=True)
    cases=[(g,p.ROOT/f'outputs/vision/provider_validation_{s}/source.mp4',0,n,('baseline','highres'),s) for g,s,n in CASES]
    cases.extend([('local',p.ROOT/'outputs/vision/possession_v2/continuous_25fps.mp4',0,325,('baseline',),None),
                  ('manual',p.ROOT/'data/videos/sample.mp4',300,240,('baseline',),None)])
    old_times=[];new_times=[]
    for group,source,start,count,variants,_sequence in cases:
        out=OUTPUT/group;out.mkdir()
        inputs={};byframe={};summaries={};expected={}
        for variant in variants:
            current=ROOT/group/variant;summary=p.read_json(current/'summary.json')
            if summary['source_sha256']!=p.digest(source) or summary['source_start_frame']!=start or summary['processed_frames']!=count:
                raise ValueError('Cached source/window mismatch')
            inputs[variant]=pd.read_csv(current/'tracks.csv');summaries[variant]=summary
            byframe[variant]={int(n):rows for n,rows in inputs[variant].groupby('source_frame')}
            expected[variant]=pd.read_csv(FROZEN/group/variant/'tracks.csv')
        kept={v:[] for v in variants};frame_details=[]
        capture=cv2.VideoCapture(str(source));capture.set(cv2.CAP_PROP_POS_FRAMES,start)
        try:
            for number in range(start,start+count):
                ok,image=capture.read()
                if not ok:raise ValueError('Source ended early')
                beginning=time.perf_counter();hull,info=region640(image);region_ms=(time.perf_counter()-beginning)*1000
                detail=dict(source_frame=number,**info,rejected_rows={})
                for variant in variants:
                    rows=byframe[variant].get(number,inputs[variant].iloc[:0])
                    beginning=time.perf_counter();yes,no=accept(rows,hull);row_ms=(time.perf_counter()-beginning)*1000
                    kept[variant].extend(yes);detail['rejected_rows'][variant]=len(no)
                    if group=='provider' and number<100 and variant=='baseline':
                        records=rows.to_dict('records')
                        if number==0:
                            for _ in range(5):filter_people(image,records)
                        beginning=time.perf_counter();filter_people(image,records);old_times.append((time.perf_counter()-beginning)*1000)
                        new_times.append(region_ms+row_ms)
                frame_details.append(detail)
                if (number-start+1)%100==0:print(group,number-start+1,count,flush=True)
        finally:capture.release()
        p.write_json(out/'frame_decisions.json',frame_details)
        result=dict(source_sha256=summaries['baseline']['source_sha256'],variants={})
        if _sequence is not None:labels,meta=references(_sequence)
        for variant in variants:
            candidate=inputs[variant].loc[sorted(kept[variant])].copy().reset_index(drop=True)
            original=expected[variant]
            # Compare every cached field. Float CSV round-trip differences are ignored only at1e-12.
            try:
                pd.testing.assert_frame_equal(candidate,original,check_exact=False,check_dtype=False,rtol=1e-12,atol=1e-12)
                identical=True
            except AssertionError:identical=False
            report['all_row_decisions_identical'] &= identical
            destination=out/variant;destination.mkdir();candidate.to_csv(destination/'tracks.csv',index=False)
            keys=['source_frame','track_id','x1','y1','x2','y2']
            left=original[keys].copy();left['full_mask_kept']=True
            right=candidate[keys].copy();right['width640_kept']=True
            changes=left.merge(right,how='outer',on=keys,indicator=True)
            changes=changes[changes['_merge']!='both'];changes.to_csv(destination/'changed_rows.csv',index=False)
            detail=dict(identical_retained_rows=identical,original_retained_rows=len(original),
                        width640_retained_rows=len(candidate),changed_row_count=len(changes),
                        source_tracks_sha256=p.digest(ROOT/group/variant/'tracks.csv'),
                        label_counts_full=original.team.value_counts().to_dict(),label_counts640=candidate.team.value_counts().to_dict())
            if _sequence is not None:
                metrics={name:evaluate(rows,labels,evaluated_frames=range(count),scene_cuts=summaries[variant]['scene_cuts'])
                         for name,rows in (('full_resolution',original),('width640',candidate))}
                detail.update(metrics,source_sha256=meta['source_sha256'],provider_gt_sha256=meta['provider_gt_sha256'],gameinfo_sha256=meta['gameinfo_sha256'])
                detail['matched_boxes_lost']=metrics['full_resolution']['matched_boxes']-metrics['width640']['matched_boxes']
                print(group,variant,{name:{key:metric[key] for key in ('matched_boxes','detection_recall','detection_precision','id_switches','fragments')}
                                    for name,metric in metrics.items()},'rowchanges',len(changes),flush=True)
            elif group=='manual':
                annotation=p.ROOT/'data/annotations/heldout_players_300_539.json';labels=p.read_json(annotation)['frames']
                detail.update(full_resolution=sparse_evaluate(original,labels),width640=sparse_evaluate(candidate,labels),
                              annotations_sha256=p.digest(annotation),limits='Sparse partly labelled assistant-reviewed frames; no dense false-positive or identity claim.')
                print('manual',variant,'rowchanges',len(changes),'matches',detail['full_resolution']['matched_boxes'],detail['width640']['matched_boxes'],flush=True)
            else:print(group,variant,'rowchanges',len(changes),flush=True)
            result['variants'][variant]=detail;p.write_json(destination/'scores.json',detail)
        report['cases' if _sequence is not None else 'supplementary'][group]=result
        p.write_json(OUTPUT/'scores.json',report)
    report['timing']=dict(full_resolution=timing(old_times),width640=timing(new_times),
                         mean_speed_ratio=statistics.mean(old_times)/statistics.mean(new_times),opencv_threads=cv2.getNumThreads())
    report['decision']='eligible_exact_parity' if report['all_row_decisions_identical'] else 'different_decisions_needs_review'
    p.write_json(OUTPUT/'scores.json',report)
    print('timing',report['timing'],flush=True)
    print('completed',report['decision'],flush=True)


if __name__=='__main__':main()
