"""Game9-only feasibility calibration for a frozen COCO sports-ball ROI teacher.

No training, downloads, target videos, or runtime/default changes. Imports are
CPU-only; use ``freeze`` before the explicit CUDA ``calibrate`` command.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/ball_training/context_019'
PATCH=SOURCE/'patch/pruned/data'
OUTPUT=ROOT/'outputs/ball_training/teacher_020'
TEACHER=ROOT/'models/yolov8m.pt'
SOURCE_SHA='5dbd7b917d5168b12d406a12f3462fc1531a98834e2ad265e59dc91d00fd203d'
PATCH_MANIFEST_SHA='37eb956ae11386070126e9aae2a3d6876cb9e56cb5140e11ae04703ebbaebf8f'
CUSTOM_007_SHA='c923fb0fa6a21afdc60c878af34302d7eecba17c1c85d5fe437b26d3b7e5e47a'
GATES=dict(source_roi_side=128,roi_border='cv2.BORDER_REFLECT_101',input_imgsz=640,
           teacher_class=32,teacher_class_name='sports ball',raw_confidence_floor=.05,
           minimum_source_side=3,maximum_source_side=36,aspect=[.4,2.5],
           maximum_candidate_center_distance=12,minimum_candidate_iou=.3,
           minimum_selected_confidence=.25,batch_size=8,maximum_rois=977)


def digest(path):
    hasher=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2)


def center(box):
    return ((box[0]+box[2])/2,(box[1]+box[3])/2)


def iou(a,b):
    intersection=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.


def geometry(box,image_shape=None):
    try:left,top,right,bottom=map(float,box)
    except (TypeError,ValueError):return False
    width,height=right-left,bottom-top
    return (all(math.isfinite(v) for v in (left,top,right,bottom))
            and 3<=width<=36 and 3<=height<=36 and .4<=width/height<=2.5
            and (image_shape is None or 0<=left<right<=image_shape[1] and 0<=top<bottom<=image_shape[0]))


def roi(image,box):
    if not geometry(box,image.shape):
        raise ValueError('Candidate geometry invalid')
    x,y=center(box);left,top=math.floor(x-64),math.floor(y-64)
    right,bottom=left+128,top+128
    pad_left,pad_top=max(0,-left),max(0,-top)
    pad_right,pad_bottom=max(0,right-image.shape[1]),max(0,bottom-image.shape[0])
    padded=cv2.copyMakeBorder(image,pad_top,pad_bottom,pad_left,pad_right,cv2.BORDER_REFLECT_101)
    result=padded[top+pad_top:bottom+pad_top,left+pad_left:right+pad_left]
    if result.shape!=(128,128,3) or result.dtype!=np.uint8:
        raise ValueError('Unexpected source ROI shape/type')
    return result,(left,top)


def gate(candidate,teacher_box,image_shape):
    return (geometry(teacher_box,image_shape) and
            math.dist(center(candidate),center(teacher_box))<=12 and iou(candidate,teacher_box)>=.3)


def validation_records():
    if digest(SOURCE/'manifest.json')!=SOURCE_SHA or digest(PATCH/'manifest.json')!=PATCH_MANIFEST_SHA:
        raise ValueError('Frozen source/patch manifest changed')
    source=read_json(SOURCE/'manifest.json');by_id={r['id']:r for r in source['frames']}
    records=[]
    for record in read_json(PATCH/'manifest.json')['records']:
        if record['split']!='val':
            continue
        row=by_id[record['source_id']]
        if record['game']!=9 or row['game']!='9' or row['split']!='val' or record['source_sha256']!=row['sha256']:
            raise ValueError('Non-game9 or changed source in calibration')
        if record['label'] not in (0,1) or not geometry(record['bbox'],(row['height'],row['width'])):
            raise ValueError('Invalid calibration target')
        if record['label']==1 and record['bbox'] not in row['bboxes']:
            raise ValueError('Positive calibration proposal is not provider GT')
        records.append(record)
    if len(records)!=977 or Counter(r['label'] for r in records)!={1:374,0:603}:
        raise ValueError('Unexpected frozen validation inventory')
    if sum(r['context_type']=='non_green_white_positive' for r in records)!=153:
        raise ValueError('Unexpected non-green validation inventory')
    return records,by_id


def freeze():
    if OUTPUT.exists():
        raise FileExistsError('Previous020 experiment preserved')
    records,_=validation_records()
    if not TEACHER.is_file():
        raise FileNotFoundError('Existing local COCO weights required; no download')
    teacher_sha=digest(TEACHER)
    if teacher_sha==CUSTOM_007_SHA:
        raise ValueError('Custom single-ball checkpoint is not COCO teacher')
    OUTPUT.mkdir(parents=True)
    write_json(OUTPUT/'validation_records.json',records)
    plan=dict(schema='coco_source_roi_teacher020',source_manifest_sha256=SOURCE_SHA,
        patch_manifest_sha256=PATCH_MANIFEST_SHA,validation_records_sha256=digest(OUTPUT/'validation_records.json'),
        teacher_path=str(TEACHER.resolve()),teacher_sha256=teacher_sha,
        teacher_origin='Existing vision.team_tracking.QUALITY_MODEL,COCOYOLOv8m,80classes; require person0 and sports ball32 before GPU.',
        gates=GATES,source_images='Reload original hash-bound source JPEGs; do not use96x96NPZ pixels.',
        counts=dict(validation_rois=len(records),positive=374,negative=603,non_green_white_positive=153),
        selection='Game9 only; strict threshold>=.25 with zero negative FP; optional<=1percent negative FP,threshold>=.25. Require100negatives and10non-greenTP. Freeze before any external scoring.',
        mapping='Ultralytics xyxy is returned in original128px ROI coordinates despite imgsz640; add integer ROI(left,top) to map to source.',
        script_sha256=digest(Path(__file__)),training_performed=False,downloads_allowed=False,
        external_video_scoring_allowed=False,production_enabled=False)
    write_json(OUTPUT/'plan.json',plan)
    print(json.dumps(plan,indent=2),flush=True)
    return plan


def operating_point(scores,records,maximum_fp_rate=0.):
    scores=np.asarray(scores,dtype=np.float64)
    if scores.shape!=(len(records),) or not np.isfinite(scores).all() or not ((0<=scores)&(scores<=1)).all():
        raise ValueError('Invalid teacher scores')
    negative=np.asarray([r['label']==0 for r in records]);positive=~negative
    nongreen=np.asarray([r['context_type']=='non_green_white_positive' for r in records])
    allowed=int(math.floor(maximum_fp_rate*int(negative.sum())))
    descending=np.sort(scores[negative])[::-1]
    if len(descending)<=allowed:
        threshold=.25 if len(descending) else 1.000001
    else:
        threshold=max(.25,float(np.nextafter(np.float32(descending[allowed]),np.float32(np.inf))))
    predicted=scores>=threshold
    result=dict(threshold=threshold,positive_count=int(positive.sum()),negative_count=int(negative.sum()),
        nongreen_positive_count=int(nongreen.sum()),true_positive=int((predicted&positive).sum()),
        nongreen_true_positive=int((predicted&nongreen).sum()),false_positive=int((predicted&negative).sum()),
        allowed_false_positives=allowed,maximum_fp_rate=maximum_fp_rate)
    result['qualified']=(negative.sum()>=100 and result['nongreen_true_positive']>=10 and
                         result['false_positive']<=allowed and .25<=threshold<=1)
    result['positive_context_true_positives']={kind:int(sum(bool(predicted[i]) for i,r in enumerate(records) if r['label']==1 and r['context_type']==kind))
        for kind in sorted({r['context_type'] for r in records if r['label']==1})}
    return result


def calibrate():
    plan=read_json(OUTPUT/'plan.json')
    if (OUTPUT/'scores.json').exists():
        raise FileExistsError('Previous020 scores preserved')
    records,by_id=validation_records()
    if plan['script_sha256']!=digest(Path(__file__)) or plan['gates']!=GATES or plan['teacher_sha256']!=digest(TEACHER):
        raise ValueError('Frozen020 code/gates/model changed')
    if plan['validation_records_sha256']!=digest(OUTPUT/'validation_records.json') or records!=read_json(OUTPUT/'validation_records.json'):
        raise ValueError('Frozen020 calibration references changed')
    # Explicit GPU command only; the shared helper installs local CUDA wheel paths.
    from experiments.ball import run_ball_pilot as runtime
    from vision.team_tracking import QUALITY_MODEL
    if Path(QUALITY_MODEL).resolve()!=TEACHER.resolve():
        raise ValueError('Teacher is not the current local quality model')
    detector=runtime.YOLO(str(TEACHER))
    if len(detector.names)!=80 or detector.names.get(0)!='person' or detector.names.get(32)!='sports ball':
        raise ValueError('Require the COCO80-class model with sports ball32, never custom007')
    device=runtime.choose_device()
    groups=defaultdict(list)
    for i,r in enumerate(records):groups[r['source_id']].append(i)
    pixels=[None]*len(records);origins=[None]*len(records)
    for source_id,indices in groups.items():
        row=by_id[source_id];path=(SOURCE/row['image']).resolve()
        if not path.is_relative_to(SOURCE.resolve()) or digest(path)!=row['sha256']:
            raise ValueError('Original source JPEG changed or escaped root')
        image=cv2.imread(str(path))
        if image is None or image.shape[:2]!=(row['height'],row['width']):
            raise ValueError('Source decode/dimensions changed')
        for index in indices:pixels[index],origins[index]=roi(image,records[index]['bbox'])
    if len(pixels)>GATES['maximum_rois']:
        raise ValueError('020 ROI inference budget exceeded')
    results=[];scores=[];started=time.perf_counter()
    for offset in range(0,len(records),8):
        batch=pixels[offset:offset+8]
        prediction=detector.predict(batch,classes=[32],conf=.05,imgsz=640,batch=8,device=device,
                                    half=False,augment=False,max_det=100,save=False,verbose=False)
        if len(prediction)!=len(batch):
            raise ValueError('Teacher returned wrong batch length')
        for j,predicted in enumerate(prediction):
            index=offset+j;record=records[index];source=by_id[record['source_id']];left,top=origins[index]
            proposals=[];score=0.
            for box,confidence,cls in zip(predicted.boxes.xyxy.cpu().tolist(),predicted.boxes.conf.cpu().tolist(),predicted.boxes.cls.cpu().tolist()):
                if int(cls)!=32:
                    raise ValueError('Non-ball teacher proposal despite class filter')
                mapped=[box[0]+left,box[1]+top,box[2]+left,box[3]+top]
                matched=gate(record['bbox'],mapped,(source['height'],source['width']))
                if matched:score=max(score,float(confidence))
                proposals.append(dict(roi_bbox=box,source_bbox=mapped,confidence=float(confidence),
                    candidate_iou=iou(record['bbox'],mapped),candidate_center_distance=math.dist(center(record['bbox']),center(mapped)),matched=matched))
            scores.append(score)
            results.append(dict(patch_index=record['patch_index'],source_id=record['source_id'],source_sha256=record['source_sha256'],
                game=9,label=record['label'],context_type=record['context_type'],candidate_bbox=record['bbox'],roi_origin=[left,top],
                roi_sha256=hashlib.sha256(pixels[index].tobytes()).hexdigest(),score=score,teacher_proposals=proposals))
        if len(results)%80==0 or len(results)==len(records):
            print('CALIBRATED',len(results),'/',len(records),'matched',sum(s>0 for s in scores),flush=True)
    write_json(OUTPUT/'scores.json',dict(plan_sha256=digest(OUTPUT/'plan.json'),records=results))
    points=dict(strict=operating_point(scores,records),one_percent=operating_point(scores,records,.01))
    result=dict(schema='coco_source_roi_teacher020_result',source_manifest_sha256=SOURCE_SHA,
        patch_manifest_sha256=PATCH_MANIFEST_SHA,teacher_sha256=plan['teacher_sha256'],
        model_names_verified=dict(class_count=80,person=0,sports_ball=32),
        roi_count=len(records),unique_source_images=len(groups),points=points,
        matched_any_teacher_proposal=sum(s>0 for s in scores),wall_seconds=time.perf_counter()-started,
        plan_sha256=digest(OUTPUT/'plan.json'),scores_sha256=digest(OUTPUT/'scores.json'),
        frozen_before_external_tests=True,external_video_scoring_performed=False,
        training_performed=False,production_enabled=False,
        limits='Component feasibility on game9 development only; no end-to-end tracking, unseen-match accuracy or live-speed claim. Sigmoid confidence is not calibrated probability.')
    write_json(OUTPUT/'result.json',result)
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['freeze','calibrate'])
    args=parser.parse_args();cv2.setNumThreads(2)
    {'freeze':freeze,'calibrate':calibrate}[args.command]()
