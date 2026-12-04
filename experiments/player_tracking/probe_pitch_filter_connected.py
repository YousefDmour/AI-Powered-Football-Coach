"""Frozen pitch mask repair: close field-line gaps and join substantial grass regions.

Inference uses only current pixels and measured box geometry. Dense and sparse
annotations are used after filtering; nothing here changes production settings.
"""
from experiments.ball import run_ball_pilot as p
from experiments.player_tracking.score_candidates import references
from vision.player_tracking_metrics import evaluate
from vision.evaluate_tracking import evaluate as sparse_evaluate

from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = p.ROOT/'outputs/vision/player_tracking_015'
OUTPUT = ROOT/'pitch_probe_connected'
CASES = (('provider',187,300),('reserved',149,200),('fresh',116,200))
POLICY = dict(hsv_lower=[35,45,35],hsv_upper=[90,255,255],
    closing_ellipse_image_height_fraction=.01,
    minimum_substantial_component_frame_fraction=.01,
    minimum_total_raw_grass_frame_fraction=.15,
    maximum_outside_bottom_center_height_fraction=.25,
    maximum_recall_decrease=.002)


def pitch_mask(image):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    raw=cv2.inRange(hsv,np.array(POLICY['hsv_lower'],np.uint8),np.array(POLICY['hsv_upper'],np.uint8))
    size=max(3,round(image.shape[0]*POLICY['closing_ellipse_image_height_fraction']))
    if size%2==0:size+=1
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
    closed=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,kernel)
    count,labels,stats,_=cv2.connectedComponentsWithStats(closed,8)
    substantial=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=raw.size*POLICY['minimum_substantial_component_frame_fraction']]
    retained=np.uint8(np.isin(labels,substantial))*255
    raw_fraction=cv2.countNonZero(raw)/raw.size
    info=dict(raw_grass_fraction=raw_fraction,closing_kernel_diameter=size,
              substantial_components=len(substantial),retained_component_fraction=cv2.countNonZero(retained)/raw.size)
    if raw_fraction<POLICY['minimum_total_raw_grass_frame_fraction'] or not substantial:
        hull=None;mask=np.full_like(raw,255);info['mode']='bypass_insufficient_grass'
    else:
        contours,_=cv2.findContours(retained,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        hull=cv2.convexHull(np.concatenate(contours))
        mask=np.zeros_like(raw);cv2.fillConvexPoly(mask,hull,255)
        info['mode']='closed_substantial_components_union_hull'
    return hull,info,dict(raw=raw,closed=closed,retained=retained,hull=mask)


def accept(rows,hull,info):
    keep=[];removed=[]
    for index,row in rows.iterrows():
        if hull is None:keep.append(index);continue
        height=float(row.y2-row.y1)
        if not np.isfinite(height) or height<=0:raise ValueError('Invalid cached person box')
        margin=height*POLICY['maximum_outside_bottom_center_height_fraction']
        distance=float(cv2.pointPolygonTest(hull,(float(row.x1+row.x2)/2,float(row.y2)),True))
        if distance>=-margin:keep.append(index)
        else:removed.append(dict(row.to_dict(),input_row=int(index),field_signed_distance_px=distance,
            allowed_outside_margin_px=margin,raw_grass_fraction=info['raw_grass_fraction'],
            reason='bottom_center_outside_current_closed_union_hull_neighborhood'))
    return keep,removed


def filter_clip(group,source,count,start,variants):
    out=OUTPUT/group;out.mkdir()
    for name in ('raw','closed','retained','hull'):(out/'masks'/name).mkdir(parents=True)
    kept={name:[] for name in variants};removed={name:[] for name in variants}
    byframe={name:{int(n):rows for n,rows in tracks.groupby('source_frame',sort=False)} for name,tracks in variants.items()}
    cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    if not cap.isOpened():raise ValueError('Source video unavailable')
    decisions=[]
    try:
        for number in range(start,start+count):
            ok,image=cap.read()
            if not ok:raise ValueError('Source video ended early')
            hull,info,masks=pitch_mask(image)
            for name,mask in masks.items():
                if not cv2.imwrite(str(out/'masks'/name/f'{number:06}.png'),mask):raise OSError('Cannot write mask')
            detail=dict(source_frame=number,**info,removals={})
            overlay=image.copy() if number in {start,start+60,start+120,start+count-1} else None
            if overlay is not None and hull is not None:cv2.polylines(overlay,[hull],True,(255,180,0),2)
            for name,tracks in variants.items():
                rows=byframe[name].get(number,tracks.iloc[:0]);indices,dropped=accept(rows,hull,info)
                kept[name].extend(indices);removed[name].extend(dropped);detail['removals'][name]=len(dropped)
                if overlay is not None and name==('highres' if 'highres' in variants else 'baseline'):
                    accepted=set(indices)
                    for index,row in rows.iterrows():
                        cv2.rectangle(overlay,(int(row.x1),int(row.y1)),(int(row.x2),int(row.y2)),
                                      (0,210,0) if index in accepted else (0,0,255),2)
            decisions.append(detail)
            if overlay is not None:
                cv2.putText(overlay,f'{group} frame{number}: kept green / removed red; closed union hull blue',
                    (12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
                cv2.imwrite(str(out/f'frame_{number:06}.jpg'),overlay)
            if (number-start+1)%50==0:print(group,number-start+1,count,flush=True)
    finally:cap.release()
    p.write_json(out/'frame_decisions.json',decisions)
    results={}
    for name,tracks in variants.items():
        filtered=tracks.loc[sorted(kept[name])].copy()
        # The probe drops rows only; no boxes, IDs, raw or smoothed teams change.
        assert filtered.equals(tracks.loc[filtered.index])
        destination=out/name;destination.mkdir()
        filtered.to_csv(destination/'tracks.csv',index=False)
        columns=list(tracks.columns)+['input_row','field_signed_distance_px','allowed_outside_margin_px','raw_grass_fraction','reason']
        pd.DataFrame(removed[name],columns=columns).to_csv(destination/'removed_rows.csv',index=False)
        results[name]=dict(filtered=filtered,removed_rows=len(removed[name]),
            geometry_and_ids_unchanged_for_retained_rows=True,
            label_counts_before=tracks.team.value_counts().to_dict(),
            label_counts_after=filtered.team.value_counts().to_dict())
    return results


def load_tracks(group,variant,source,start,count):
    current=ROOT/group/variant;summary=p.read_json(current/'summary.json')
    if (summary['source_sha256']!=p.digest(source) or summary['source_start_frame']!=start
            or summary['processed_frames']!=count):raise ValueError('Cached tracks source/window mismatch')
    rows=pd.read_csv(current/'tracks.csv')
    if not set(rows.source_frame).issubset(range(start,start+count)):raise ValueError('Row outside frame window')
    return rows,summary


def dense_score(tracks,labels,meta,count,summary):
    score=evaluate(tracks,labels,evaluated_frames=range(count),scene_cuts=summary['scene_cuts'])
    score.update(source_sha256=meta['source_sha256'],provider_gt_sha256=meta['provider_gt_sha256'],
                 gameinfo_sha256=meta['gameinfo_sha256'])
    return score


def comparison(before,after):
    loss=before['detection_recall']-after['detection_recall']
    passed=loss<=POLICY['maximum_recall_decrease']+1e-12
    keys=('prediction_boxes','matched_boxes','unmatched_predictions','detection_recall','detection_precision',
          'id_switches','fragments','identity_purity','identity_collisions')
    return dict(recall_guard_passed=passed,recall_decrease=loss,
                decision='eligible_for_review' if passed else 'reject_recall_loss',
                deltas={key:after[key]-before[key] for key in keys})


def supplementary(report):
    cases=[('local',p.ROOT/'outputs/vision/possession_v2/continuous_25fps.mp4',0,325),
           ('manual',p.ROOT/'data/videos/sample.mp4',300,240)]
    report['supplementary']={}
    for group,source,start,count in cases:
        tracks,summary=load_tracks(group,'baseline',source,start,count)
        if group=='manual':
            frozen=p.read_json(p.ROOT/'data/validation/heldout_300_539.json')
            if summary['source_sha256']!=frozen['sha256']['data/videos/sample.mp4']:raise ValueError('Frozen manual source changed')
        result=filter_clip(group,source,count,start,dict(baseline=tracks))['baseline']
        filtered=result.pop('filtered')
        result.update(source_sha256=summary['source_sha256'],source_tracks_sha256=p.digest(ROOT/group/'baseline/tracks.csv'),
                      retained_rows=len(filtered),original_rows=len(tracks),source_start_frame=start,
                      processed_frames=count,scene_cuts=summary['scene_cuts'],
                      source_fps=summary['source_fps'],notes='Row counts and label distributions are diagnostics, not accuracy. No local dense person reference.')
        if group=='manual':
            annotation=p.ROOT/'data/annotations/heldout_players_300_539.json'
            labels=p.read_json(annotation)['frames']
            result.update(before=sparse_evaluate(tracks,labels),after=sparse_evaluate(filtered,labels),
                annotations_sha256=p.digest(annotation),
                notes='Five partly labelled assistant-reviewed frames, not independent human truth. '
                      'Unlabelled predictions are not false positives. Sparse ID changes omit between-frame switches.')
        report['supplementary'][group]=result
        p.write_json(OUTPUT/group/'diagnostics.json',result)
        p.write_json(OUTPUT/'scores.json',report)
        print('supplementary',group,{key:result[key] for key in ('original_rows','retained_rows','removed_rows')},flush=True)
        if group=='manual':print('manual metrics',result['before'],result['after'],flush=True)


def main():
    cv2.setNumThreads(2)
    if OUTPUT.exists():raise FileExistsError(f'Existing experiment is preserved: {OUTPUT}')
    OUTPUT.mkdir()
    p.write_json(OUTPUT/'plan.json',dict(policy=POLICY,script_sha256=p.digest(Path(__file__)),
        ordered_cases=[dict(group=g,sequence=s,frames=n) for g,s,n in CASES],
        inference='Current-frame HSV grass; ellipse closing diameter round(imageheight*.01) adjusted odd>=3; '
                  'union connected closed-green components>=1% framearea; convex hull of union. '
                  'Bypass when total raw grass<15% or no substantial components. '
                  'Accept measured box bottom center inside hull or outside by at most .25boxheight. No GT or future pixels enter decisions.',
        limits='A second structural mask variant after visually identifying that white halfway lines split grass. '
               'Thresholds fixed before scoring; all previously inspected dense clips are regression cases. '
               'Supplementary local/manual run only if every dense baseline/highres case loses at most0.2pp recall. '
               'No production default changes; removing person rows would need ball/possession integration verification.'))
    report=dict(policy=POLICY,production_defaults_changed=False,cases={})
    all_passed=True
    for group,sequence,count in CASES:
        labels,meta=references(sequence)
        if [r['source_frame'] for r in meta['frames']]!=list(range(count)):raise ValueError('Provider frame map mismatch')
        source=p.ROOT/f'outputs/vision/provider_validation_{sequence}/source.mp4'
        variants={};summaries={}
        for variant in ('baseline','highres'):
            variants[variant],summaries[variant]=load_tracks(group,variant,source,0,count)
        filtered=filter_clip(group,source,count,0,variants)
        case=dict(sequence=sequence,source_sha256=meta['source_sha256'],variants={})
        for variant,tracks in variants.items():
            detail=filtered[variant];after_rows=detail.pop('filtered')
            before=dense_score(tracks,labels,meta,count,summaries[variant])
            after=dense_score(after_rows,labels,meta,count,summaries[variant])
            detail.update(before=before,after=after,comparison=comparison(before,after),
                          input_summary=summaries[variant],source_tracks_sha256=p.digest(ROOT/group/variant/'tracks.csv'))
            case['variants'][variant]=detail
            all_passed=all_passed and detail['comparison']['recall_guard_passed']
            p.write_json(OUTPUT/group/variant/'scores.json',detail)
            keys=('detection_recall','detection_precision','id_switches','fragments','identity_purity')
            print(group,variant,dict(before={k:before[k] for k in keys},after={k:after[k] for k in keys},
                comparison=detail['comparison'],removed_rows=detail['removed_rows']),flush=True)
        report['cases'][group]=case;p.write_json(OUTPUT/'scores.json',report)
    report['all_dense_recall_guards_passed']=all_passed
    if all_passed:supplementary(report)
    else:report['supplementary']=dict(status='skipped_dense_recall_guard_failure')
    p.write_json(OUTPUT/'scores.json',report)
    print('completed connected pitch probe',all_passed,'production unchanged',flush=True)


if __name__=='__main__':main()
