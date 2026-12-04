"""Prepare source-bound game4/train and game6/validation ball-context patches."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from vision.airborne_recovery import small_white_ball
from vision.ball_tracking import valid_ball

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/ball_training/pilot_008_expanded'
OUTPUT=ROOT/'outputs/ball_training/patch_018'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def crop_patch(image,bbox):
    """Return96x96 uint8 BGR from fixed64px source context, reflect101 edges."""
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Patch source must be uint8 BGR')
    box=tuple(float(v) for v in bbox)
    if len(box)!=4 or not all(math.isfinite(v) for v in box) or box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError('Patch box must be finite and positive')
    x,y=(box[0]+box[2])/2,(box[1]+box[3])/2
    left,top=math.floor(x-32),math.floor(y-32);right,bottom=left+64,top+64
    h,w=image.shape[:2]
    pad_left,pad_top=max(0,-left),max(0,-top)
    pad_right,pad_bottom=max(0,right-w),max(0,bottom-h)
    padded=cv2.copyMakeBorder(image,pad_top,pad_bottom,pad_left,pad_right,cv2.BORDER_REFLECT_101)
    patch=padded[top+pad_top:bottom+pad_top,left+pad_left:right+pad_left]
    if patch.shape!=(64,64,3):raise ValueError('Incomplete source context')
    return cv2.resize(patch,(96,96),interpolation=cv2.INTER_LINEAR)


def scan_sources():
    expansion=json.loads((SOURCE/'expansion.json').read_text(encoding='utf-8'))
    if set(expansion['train_games'])!={'4','6'}:raise ValueError('Unexpected source game inventory')
    counts={game:Counter() for game in (4,6)};inventory=[];seen={}
    for index,row in enumerate(expansion['frames']):
        group=row['source_group'];game=int(group.removeprefix('soccernet_game_'))
        if group!=f'soccernet_game_{game}' or game not in counts:raise ValueError('Unapproved source group')
        path=SOURCE/'development'/row['image']
        if not path.resolve().is_relative_to((SOURCE/'development').resolve()):raise ValueError('Invalid source path')
        sha=digest(path)
        if sha!=row['sha256']:raise ValueError('Source image hash mismatch')
        if sha in seen and seen[sha]!=game:raise ValueError('Train/validation image overlap')
        seen[sha]=game
        image=cv2.imread(str(path))
        if image is None or image.shape[:2]!=(row['height'],row['width']):raise ValueError('Source shape mismatch')
        if row.get('status')!='visible' or not row.get('bboxes'):raise ValueError('Missing GT image cannot label negatives')
        boxes=[];kinds=[]
        for box in row['bboxes']:
            box=list(map(float,box));boxes.append(box)
            if valid_ball(image,box):kind='green_positive'
            elif small_white_ball(image,box):kind='non_green_positive'
            else:kind='excluded_gt'
            kinds.append(kind);counts[game][kind]+=1
        counts[game]['images']+=1
        inventory.append(dict(id=row['id'],image=row['image'],sha256=sha,
            sequence=row['sequence'],source_frame=row['source_frame'],group=group,
            game=game,bboxes=boxes,gt_kinds=kinds))
        if (index+1)%250==0:print('verified',index+1,flush=True)
    report=dict(source_expansion_sha256=digest(SOURCE/'expansion.json'),
        counts={str(game):dict(value) for game,value in counts.items()},
        eligible=all(counts[game]['non_green_positive']>=50 for game in counts),
        policy='Only source-bound provider-positive images in games4/6. Nongreen GT passes small_white_ball and fails valid_ball; excluded GT never becomes a negative.')
    return report,inventory



def _iou(a,b):
    intersection=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.


def _center(box):
    return ((box[0]+box[2])/2,(box[1]+box[3])/2)


def _negative_candidate(image,box,truth):
    if valid_ball(image,box) or not small_white_ball(image,box):return False
    return all(math.dist(_center(box),_center(gt))>max(40.,3*max(gt[2]-gt[0],gt[3]-gt[1]))
               and _iou(box,gt)<.1 for gt in truth)


def _record(row,box,label,context_type,**extra):
    return dict(source_id=row['id'],source_image=row['image'],source_sha256=row['sha256'],
        sequence=row['sequence'],source_frame=row['source_frame'],group=row['group'],
        game=row['game'],split='train' if row['game']==4 else 'val',bbox=list(map(float,box)),
        label=label,context_type=context_type,**extra)



def _spread_negatives(records,limit,rng):
    """Round-robin sequence/frame coverage before extra proposals per frame."""
    from collections import deque
    groups={}
    for record in records:
        groups.setdefault(record['sequence'],{}).setdefault(record['source_id'],[]).append(record)
    sequences=sorted(groups);rng.shuffle(sequences)
    queues={sequence:deque(np.asarray(sorted(groups[sequence]))[rng.permutation(len(groups[sequence]))].tolist())
            for sequence in sequences}
    selected=[]
    while len(selected)<min(limit,len(records)):
        progressed=False
        for sequence in sequences:
            queue=queues[sequence]
            if not queue:continue
            source_id=queue.popleft();values=groups[sequence][source_id]
            selected.append(values.pop(0));progressed=True
            if values:queue.append(source_id)
            if len(selected)>=limit:break
        if not progressed:break
    return selected


def _write_patches(entries,summary,rng,archive_existing=False):
    destination=OUTPUT/'data'
    if len(entries)>6000:raise ValueError('Patch budget exceeded')
    if archive_existing:
        archive=destination/'initial_balanced'
        if archive.exists():raise FileExistsError('Existing intermediate archive preserved')
        existing=[destination/name for name in ('patches.npz','manifest.json','summary.json') if (destination/name).exists()]
        if existing:
            archive.mkdir()
            for path in existing:path.rename(archive/path.name)
    order=rng.permutation(len(entries));entries=[entries[int(i)] for i in order]
    patches=np.stack([patch for patch,record in entries]).astype(np.uint8,copy=False)
    records=[dict(record,patch_index=i) for i,(patch,record) in enumerate(entries)]
    labels=np.asarray([record['label'] for record in records],np.uint8)
    games=np.asarray([record['game'] for record in records],np.uint8)
    kinds=np.asarray([{'hard_negative':0,'non_green_positive':1,'green_positive':2}[record['context_type']]
                      for record in records],np.uint8)
    with (destination/'patches.npz').open('xb') as stream:
        np.savez_compressed(stream,patches=patches,labels=labels,games=games,kinds=kinds)
    with (destination/'manifest.json').open('x',encoding='utf-8') as stream:
        json.dump(records,stream,indent=2)
    summary.update(total_patches=len(records),npz_sha256=digest(destination/'patches.npz'),
        manifest_sha256=digest(destination/'manifest.json'),script_sha256=digest(Path(__file__)),
        final_negative_policy='Up to3hardnegatives per positive pergame; deterministic sequence/frame round-robin. Class weighting handled by parenttrainer; no easy/synthetic negatives.')
    with (destination/'summary.json').open('x',encoding='utf-8') as stream:json.dump(summary,stream,indent=2)
    print(json.dumps(summary,indent=2),flush=True)
    return summary


def finalize_mined_dataset():
    """Reuse the single completed detector harvest after the negative-ratio update."""
    destination=OUTPUT/'data'
    summary=json.loads((destination/'mining_summary.json').read_text(encoding='utf-8'))
    inventory=json.loads((OUTPUT/'source_inventory.json').read_text(encoding='utf-8'))
    negative=json.loads((destination/'mined_negatives.json').read_text(encoding='utf-8'))
    if digest(SOURCE/'expansion.json')!=summary['source_expansion_sha256']:raise ValueError('Source changed')
    rng=np.random.default_rng(42);selected=[];by_id={row['id']:row for row in inventory}
    positive_counts={};negative_counts={}
    # Identical positive selection to the initial plan: all eligible nongreen GT
    # and an equal uniformly selected green GT sample in each source game.
    for game in (4,6):
        nongreen=[];green=[]
        for row in inventory:
            if row['game']!=game:continue
            for box,kind in zip(row['bboxes'],row['gt_kinds']):
                record=_record(row,box,1,kind)
                if kind=='non_green_positive':nongreen.append(record)
                elif kind=='green_positive':green.append(record)
        if len(nongreen)<50 or len(green)<len(nongreen):raise ValueError('Positive balance unavailable')
        choices=rng.permutation(len(green))[:len(nongreen)]
        records=nongreen+[green[int(i)] for i in choices];selected.extend(records);positive_counts[game]=len(records)
    for game in (4,6):
        candidates=[record for record in negative if record['game']==game]
        retained=_spread_negatives(candidates,3*positive_counts[game],rng)
        selected.extend(retained);negative_counts[game]=len(retained)
        summary['counts'][str(game)].update(retained_hard_negative=len(retained),
            negative_to_positive_ratio=len(retained)/positive_counts[game],
            retained_negative_frames=len({record['source_id'] for record in retained}),
            retained_negative_sequences=len({record['sequence'] for record in retained}))
    if negative_counts[6]<100:raise ValueError('Fewer than100validation hardnegatives; no finalNPZ')
    entries=[]
    by_source={}
    for record in selected:by_source.setdefault(record['source_id'],[]).append(record)
    for source_id,records in by_source.items():
        source=by_id[source_id];path=SOURCE/'development'/source['image']
        if digest(path)!=source['sha256']:raise ValueError('Source changed after detector mining')
        image=cv2.imread(str(path))
        if image is None:raise ValueError('Cannot decode source')
        for record in records:entries.append((crop_patch(image,record['bbox']),record))
    summary['cached_harvest_sha256']=digest(destination/'mined_negatives.json')
    summary['mining_summary_sha256']=digest(destination/'mining_summary.json')
    return _write_patches(entries,summary,rng,archive_existing=True)

def build_dataset():
    # Delayed import activates only the existing local CUDA runtime. Importing
    # crop_patch for inference does not initialize Torch or run mining.
    from experiments.ball import run_ball_pilot as p
    from ultralytics import YOLO
    if (OUTPUT/'data').exists():raise FileExistsError('Existing patch dataset preserved')
    audit=json.loads((OUTPUT/'counts.json').read_text(encoding='utf-8'))
    inventory=json.loads((OUTPUT/'source_inventory.json').read_text(encoding='utf-8'))
    if not audit['eligible']:raise ValueError('Insufficient nongreen positives')
    if digest(SOURCE/'expansion.json')!=audit['source_expansion_sha256']:
        raise ValueError('Source expansion changed after count audit')
    checkpoint=ROOT/'outputs/ball_training/pilot_010_medium_expanded/training/weights/best.pt'
    if not checkpoint.is_file():raise FileNotFoundError('Existing010checkpoint required; no download allowed')
    checkpoint_hash=digest(checkpoint)
    rng=np.random.default_rng(42)
    positives={4:[],6:[]};negative_refs={4:[],6:[]}
    for game in (4,6):
        nongreen=[];green=[]
        for index,row in enumerate(inventory):
            if row['game']!=game:continue
            for box_index,kind in enumerate(row['gt_kinds']):
                if kind=='non_green_positive':nongreen.append((index,box_index,kind))
                elif kind=='green_positive':green.append((index,box_index,kind))
        if len(nongreen)<50 or len(green)<len(nongreen):
            raise ValueError('Cannot construct requested positive context balance')
        selected=rng.permutation(len(green))[:len(nongreen)]
        positives[game]=nongreen+[green[int(i)] for i in selected]
    selected_positive={}
    for game,items in positives.items():
        for index,box_index,kind in items:selected_positive.setdefault(index,[]).append((box_index,kind))
    destination=OUTPUT/'data';destination.mkdir(parents=True)
    positive_patches={4:[],6:[]};negative_patches={4:[],6:[]}
    device=p.choose_device();detector=YOLO(str(checkpoint))
    if str(detector.names.get(0,'')).lower() not in ('ball','sports ball'):
        raise ValueError('010class0must be ball')
    for index,row in enumerate(inventory):
        if row['game'] not in (4,6) or not row['bboxes']:raise ValueError('Unapproved/missingGT source')
        path=SOURCE/'development'/row['image']
        if digest(path)!=row['sha256']:raise ValueError('Source changed during mining')
        image=cv2.imread(str(path))
        if image is None:raise ValueError('Cannot decode mining source')
        for box_index,kind in selected_positive.get(index,[]):
            box=row['bboxes'][box_index]
            positive_patches[row['game']].append((crop_patch(image,box),_record(row,box,1,kind)))
        candidates=[]
        for size in (960,1280):
            boxes=detector.predict(image,classes=[0],conf=.05,imgsz=size,device=device,verbose=False)[0].boxes
            for box,confidence in zip(boxes.xyxy.cpu().tolist(),boxes.conf.cpu().tolist()):
                if _negative_candidate(image,box,row['bboxes']):
                    candidates.append(dict(bbox=box,confidence=float(confidence),imgsz=size))
        candidates.sort(key=lambda candidate:(-candidate['confidence'],*candidate['bbox'],candidate['imgsz']))
        distinct=[]
        for candidate in candidates:
            if any(math.dist(_center(candidate['bbox']),_center(other['bbox']))<20
                   or _iou(candidate['bbox'],other['bbox'])>=.1 for other in distinct):continue
            distinct.append(candidate)
            if len(distinct)==4:break
        for candidate in distinct:
            box=candidate['bbox']
            record=_record(row,box,0,'hard_negative',detector_confidence=candidate['confidence'],
                detector_imgsz=candidate['imgsz'],detector_sha256=checkpoint_hash,
                known_gt_boxes=row['bboxes'])
            negative_refs[row['game']].append(record)
            negative_patches[row['game']].append((crop_patch(image,box),record))
        if (index+1)%100==0:
            print('mined',index+1,'hardnegatives',{game:len(values) for game,values in negative_patches.items()},flush=True)
    summary=dict(source_expansion_sha256=audit['source_expansion_sha256'],
        source_inventory_sha256=digest(OUTPUT/'source_inventory.json'),
        detector_checkpoint=str(checkpoint),detector_sha256=checkpoint_hash,seed=42,
        crop=dict(source_context=[64,64],output_shape=[96,96,3],order='BGR',dtype='uint8',
                  border='cv2.BORDER_REFLECT_101',resize='cv2.INTER_LINEAR'),
        mining=dict(scales=[960,1280],minimum_raw_confidence=.05,maximum_negatives_per_frame=4,
            minimum_distinct_center_distance=20,maximum_distinct_iou=.1,
            known_ball_center_exclusion='greater than max(40,3*GTmaxside) for ALL knownGTballs',
            maximum_gt_iou=.1,non_green='small_white_ball AND NOT valid_ball'),
        counts={},limits='Provider-known positive frames only; no missing-GT negatives. Game4train/game6validation. Proposal model010 previously trained on both source games, so validation is patch-classifier validation, not an unseen-detector-game benchmark.')
    all_patches=[]
    for game in (4,6):
        positive=positive_patches[game];negative=negative_patches[game]
        summary['counts'][str(game)]=dict(positive=len(positive),non_green_positive=len(positives[game])//2,
            green_positive=len(positives[game])//2,mined_hard_negative=len(negative),
            required_balanced_negative=len(positive),balanced_ready=len(negative)>=len(positive))
    (destination/'mining_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (destination/'mined_negatives.json').write_text(json.dumps([r for rows in negative_refs.values() for r in rows],indent=2),encoding='utf-8')
    if not all(row['balanced_ready'] for row in summary['counts'].values()):
        raise ValueError('Insufficient hard negatives for requested class balance; noNPZwritten')
    for game in (4,6):
        positive=positive_patches[game];negative=negative_patches[game]
        chosen=rng.permutation(len(negative))[:len(positive)]
        all_patches.extend(positive+[negative[int(i)] for i in chosen])
    if len(all_patches)>6000:raise ValueError('Patch budget exceeded; no truncation of required positives')
    order=rng.permutation(len(all_patches));all_patches=[all_patches[int(i)] for i in order]
    patches=np.stack([patch for patch,record in all_patches]).astype(np.uint8,copy=False)
    records=[dict(record,patch_index=i) for i,(patch,record) in enumerate(all_patches)]
    labels=np.asarray([record['label'] for record in records],np.uint8)
    games=np.asarray([record['game'] for record in records],np.uint8)
    np.savez_compressed(destination/'patches.npz',patches=patches,labels=labels,games=games)
    (destination/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    summary.update(total_patches=len(records),npz_sha256=digest(destination/'patches.npz'),
        manifest_sha256=digest(destination/'manifest.json'),script_sha256=digest(Path(__file__)))
    (destination/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--count-only',action='store_true')
    actions.add_argument('--build',action='store_true')
    actions.add_argument('--finalize-mined',action='store_true')
    args=parser.parse_args();cv2.setNumThreads(2)
    if args.finalize_mined:return finalize_mined_dataset()
    if args.build:return build_dataset()
    if (OUTPUT/'data').exists():raise FileExistsError('Existing patch dataset preserved')
    if (OUTPUT/'counts.json').exists():raise FileExistsError('Existing source count audit preserved')
    report,inventory=scan_sources();OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/'counts.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (OUTPUT/'source_inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    if not report['eligible']:print('STOP: insufficient nongreen positive data',flush=True)


if __name__=='__main__':main()
