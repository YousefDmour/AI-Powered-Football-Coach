"""Fixed current-frame pitch-neighborhood filter probe on cached measured boxes.

This experiment never runs detection or modifies production defaults. The filter
uses pixels and box geometry only. Provider labels are used afterwards to score
whether the fixed rule removes real people as well as unmatched detections.
"""
from experiments.ball import run_ball_pilot as p
from experiments.player_tracking.score_candidates import references
from vision.player_tracking_metrics import evaluate

import cv2
import numpy as np
import pandas as pd

ROOT = p.ROOT / 'outputs/vision/player_tracking_015'
OUTPUT = ROOT / 'pitch_probe'
CASES = (('provider', 187, 300), ('reserved', 149, 200), ('fresh', 116, 200))
POLICY = dict(hsv_lower=[35,45,35], hsv_upper=[90,255,255],
              minimum_component_frame_fraction=.15,
              maximum_outside_bottom_center_height_fraction=.25,
              maximum_recall_decrease=.002)


def pitch_hull(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, np.asarray(POLICY['hsv_lower'], np.uint8),
                        np.asarray(POLICY['hsv_upper'], np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grass, connectivity=8)
    if count <= 1:
        return None, 0., np.full(grass.shape, 255, np.uint8)
    index = 1 + int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    area_fraction = float(stats[index,cv2.CC_STAT_AREA]) / grass.size
    if area_fraction < POLICY['minimum_component_frame_fraction']:
        return None, area_fraction, np.full(grass.shape, 255, np.uint8)
    component = np.uint8(labels == index) * 255
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = np.concatenate(contours)
    hull = cv2.convexHull(points)
    mask = np.zeros_like(grass)
    cv2.fillConvexPoly(mask, hull, 255)
    return hull, area_fraction, mask


def filter_rows(rows, hull, area_fraction):
    keep, removed = [], []
    for index, row in rows.iterrows():
        if hull is None:
            keep.append(index)
            continue
        height = float(row.y2 - row.y1)
        if not np.isfinite(height) or height <= 0:
            raise ValueError('A cached box has invalid geometry')
        center = (float(row.x1+row.x2)/2, float(row.y2))
        distance = float(cv2.pointPolygonTest(hull, center, True))
        margin = POLICY['maximum_outside_bottom_center_height_fraction'] * height
        if distance >= -margin:
            keep.append(index)
        else:
            removed.append(dict(row.to_dict(), input_row=int(index),
                field_signed_distance_px=distance, allowed_outside_margin_px=margin,
                largest_grass_component_fraction=area_fraction,
                reason='bottom_center_outside_current_pitch_neighborhood'))
    return keep, removed


def score(rows, labels, meta, count, summary):
    result = evaluate(rows, labels, evaluated_frames=range(count), scene_cuts=summary['scene_cuts'])
    result.update(source_sha256=meta['source_sha256'], provider_gt_sha256=meta['provider_gt_sha256'],
                  gameinfo_sha256=meta['gameinfo_sha256'])
    return result


def comparison(before, after):
    recall_decrease = before['detection_recall'] - after['detection_recall']
    guarded = recall_decrease <= POLICY['maximum_recall_decrease'] + 1e-12
    keys = ('prediction_boxes','matched_boxes','unmatched_predictions','detection_recall',
            'detection_precision','id_switches','fragments','identity_purity','identity_collisions')
    return dict(recall_guard_passed=guarded, recall_decrease=recall_decrease,
                decision='eligible_for_review' if guarded else 'reject_recall_loss',
                deltas={key:after[key]-before[key] for key in keys})


def main():
    cv2.setNumThreads(2)
    if OUTPUT.exists():
        raise FileExistsError(f'Existing experiment is preserved: {OUTPUT}')
    OUTPUT.mkdir()
    p.write_json(OUTPUT/'plan.json',dict(policy=POLICY,
        cases=[dict(group=g,sequence=s,frames=n) for g,s,n in CASES],
        inference='Current frame HSV grass, largest connected component, convex hull, '
                  'bbox bottom-center signed hull distance with a quarter box-height outside margin. '
                  'When grass component is below15% of image, bypass the filter. No labels or future frames enter the decision.',
        masks='Saved PNGs show the convex field hull; each box also gets its stated height-relative outside margin. '
              'A full white mask means bypass. No absent player box is fabricated.',
        limits='All clips have previously been inspected. This is a fixed heuristic probe, not an independent benchmark. '
               'MOT references include referee and goalkeeper persons. No player identity, speed or tactical event is inferred.'))
    report = dict(policy=POLICY, production_defaults_changed=False, cases={})
    for group, sequence, count in CASES:
        out = OUTPUT/group
        masks = out/'masks'
        masks.mkdir(parents=True)
        labels, meta = references(sequence)
        if [r['source_frame'] for r in meta['frames']] != list(range(count)):
            raise ValueError('Provider frame map mismatch')
        source = p.ROOT/f'outputs/vision/provider_validation_{sequence}/source.mp4'
        variants, summaries, frames_by_variant = {}, {}, {}
        for variant in ('baseline','highres'):
            current = ROOT/group/variant
            summary = p.read_json(current/'summary.json')
            if (summary['source_sha256'] != meta['source_sha256'] or summary['source_start_frame'] != 0
                    or summary['processed_frames'] != count):
                raise ValueError('Cached person detections have different source/window')
            tracks = pd.read_csv(current/'tracks.csv')
            if not set(tracks.source_frame).issubset(range(count)):
                raise ValueError('Cached row outside source window')
            variants[variant], summaries[variant] = tracks, summary
            frames_by_variant[variant] = {int(n):rows for n,rows in tracks.groupby('source_frame',sort=False)}
        kept = {name:[] for name in variants}
        removed = {name:[] for name in variants}
        frame_details = []
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():raise ValueError('Source video cannot be decoded')
        try:
            for frame_number in range(count):
                ok, image = capture.read()
                if not ok:raise ValueError('Source video ended early')
                hull, fraction, mask = pitch_hull(image)
                if not cv2.imwrite(str(masks/f'{frame_number:06}.png'),mask):
                    raise OSError('Could not save diagnostic field mask')
                detail = dict(source_frame=frame_number,
                    mask_mode='bypass_insufficient_grass' if hull is None else 'largest_component_convex_hull',
                    largest_grass_component_fraction=fraction, removals={})
                overlay = image.copy() if frame_number in {0,60,120,count-1} else None
                if overlay is not None and hull is not None:
                    cv2.polylines(overlay,[hull],True,(255,180,0),2)
                for variant, tracks in variants.items():
                    rows = frames_by_variant[variant].get(frame_number, tracks.iloc[:0])
                    accepted, dropped = filter_rows(rows,hull,fraction)
                    kept[variant].extend(accepted)
                    removed[variant].extend(dropped)
                    detail['removals'][variant] = len(dropped)
                    if overlay is not None and variant=='highres':
                        accepted_set = set(accepted)
                        for index,row in rows.iterrows():
                            color = (0,210,0) if index in accepted_set else (0,0,255)
                            cv2.rectangle(overlay,(int(row.x1),int(row.y1)),(int(row.x2),int(row.y2)),color,2)
                frame_details.append(detail)
                if overlay is not None:
                    cv2.putText(overlay,f'{group} frame{frame_number}: highres kept green / removed red; hull blue',
                                (12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
                    cv2.imwrite(str(out/f'frame_{frame_number:06}.jpg'),overlay)
                if (frame_number+1)%50==0:print(group,frame_number+1,count,flush=True)
        finally:
            capture.release()
        p.write_json(out/'frame_masks.json',frame_details)
        case = dict(sequence=sequence,source_sha256=meta['source_sha256'],variants={})
        for variant, tracks in variants.items():
            filtered = tracks.loc[sorted(kept[variant])].copy()
            destination = out/variant
            destination.mkdir()
            filtered.to_csv(destination/'tracks.csv',index=False)
            pd.DataFrame(removed[variant]).to_csv(destination/'removed_rows.csv',index=False)
            before = score(tracks,labels,meta,count,summaries[variant])
            after = score(filtered,labels,meta,count,summaries[variant])
            result = dict(before=before,after=after,comparison=comparison(before,after),
                          removed_rows=len(removed[variant]),
                          source_tracks_sha256=p.digest(ROOT/group/variant/'tracks.csv'),
                          input_summary=summaries[variant])
            p.write_json(destination/'scores.json',result)
            case['variants'][variant] = result
            compact={name:{key:metric[key] for key in ('detection_recall','detection_precision',
                'id_switches','fragments','identity_purity')} for name,metric in (('before',before),('after',after))}
            compact['comparison']=result['comparison'];compact['removed_rows']=len(removed[variant])
            print(group,variant,compact,flush=True)
        report['cases'][group]=case
        p.write_json(OUTPUT/'scores.json',report)
    print('completed pitch probe; no production defaults changed',flush=True)


if __name__=='__main__':
    main()
