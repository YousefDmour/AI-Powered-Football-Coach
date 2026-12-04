"""Prepare match-separated 019 context patches; audit is CPU-only.

GPU mining is explicit: ``mine --checkpoint <completed 019 ball detector>``.
Imports never initialize Torch, Ultralytics, network work, or dataset writes.
"""
import argparse
import csv
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from experiments.integrated.prepare_patch_018 import crop_patch
from vision.airborne_recovery import small_white_ball
from vision.ball_tracking import valid_ball

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/ball_training/context_019'
OUTPUT = SOURCE / 'patch'
SOURCE_SHA = '5dbd7b917d5168b12d406a12f3462fc1531a98834e2ad265e59dc91d00fd203d'
GAMES = {'train': {4, 6}, 'val': {9}}
KIND_IDS = {'hard_negative': 0, 'non_green_white_positive': 1,
            'green_positive': 2, 'other_geometry_positive': 3}


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def geometry_valid(box, shape=None):
    try:
        left, top, right, bottom = map(float, box)
    except (ValueError, TypeError):
        return False
    width, height = right-left, bottom-top
    return (all(math.isfinite(v) for v in (left, top, right, bottom))
            and 3 <= width <= 36 and 3 <= height <= 36 and .4 <= width/height <= 2.5
            and (shape is None or 0 <= left < right <= shape[1] and 0 <= top < bottom <= shape[0]))


def iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0]))*max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.


def center(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def negative_candidate(image, box, truths):
    if not truths or not geometry_valid(box, image.shape) or valid_ball(image, box):
        return False
    return all(math.dist(center(box), center(gt)) > max(40., 3*max(gt[2]-gt[0], gt[3]-gt[1]))
               and iou(box, gt) < .1 for gt in truths)


def sources():
    if digest(SOURCE/'manifest.json') != SOURCE_SHA:
        raise ValueError('Frozen 019 source manifest changed')
    manifest = read_json(SOURCE/'manifest.json')
    if manifest['splits'] != {'train': ['4', '6'], 'val': ['9']}:
        raise ValueError('Unexpected source split')
    seen = set()
    for row in manifest['frames']:
        if int(row['game']) not in GAMES.get(row['split'], set()) or row['official_split'] != 'train':
            raise ValueError('Source game/split leak')
        if row['status'] != 'visible' or not row['bboxes']:
            raise ValueError('Missing GT cannot create a negative frame')
        if row['sha256'] in seen:
            raise ValueError('Duplicate source image across patch sources')
        seen.add(row['sha256'])
    return manifest['frames']


def load_image(row):
    path = (SOURCE/row['image']).resolve()
    if not path.is_relative_to(SOURCE.resolve()) or digest(path) != row['sha256']:
        raise ValueError('Patch image escaped source or changed bytes')
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != (row['height'], row['width']):
        raise ValueError('Patch image dimension/decode failure')
    for box in row['bboxes']:
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
            raise ValueError('Invalid provider GT')
        if not 0 <= box[0] < box[2] <= row['width'] or not 0 <= box[1] < box[3] <= row['height']:
            raise ValueError('Non-positive/outside provider GT')
    return image


def record(row, box, label, kind, **extra):
    return dict(source_id=row['id'], source_image=row['image'], source_sha256=row['sha256'],
                source_frame=row['source_frame'], sequence=row['sequence'], action=row['action'],
                game=int(row['game']), split=row['split'], bbox=list(map(float, box)),
                label=int(label), context_type=kind, **extra)


def round_robin(records, limit, seed=42):
    """Deterministic sequence and source-frame coverage before second proposals."""
    rng = np.random.default_rng(seed)
    grouped = defaultdict(lambda: defaultdict(list))
    for row in records:
        grouped[row['sequence']][row['source_id']].append(row)
    sequences = sorted(grouped)
    rng.shuffle(sequences)
    queues = {}
    for sequence in sequences:
        names = sorted(grouped[sequence])
        rng.shuffle(names)
        queues[sequence] = deque(names)
    selected = []
    while len(selected) < min(limit, len(records)):
        progressed = False
        for sequence in sequences:
            queue = queues[sequence]
            if not queue:
                continue
            source_id = queue.popleft()
            proposals = grouped[sequence][source_id]
            selected.append(proposals.pop(0))
            if proposals:
                queue.append(source_id)
            progressed = True
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return selected


def audit():
    if (OUTPUT/'data/patches.npz').exists():
        raise FileExistsError('Completed patch dataset preserved')
    rows = sources()
    positives, inventory = [], []
    for index, row in enumerate(rows):
        image = load_image(row)
        kinds = []
        for box in row['bboxes']:
            if not geometry_valid(box, image.shape):
                kind = 'unsupported_geometry_gt'
            elif valid_ball(image, box):
                kind = 'green_positive'
            elif small_white_ball(image, box):
                kind = 'non_green_white_positive'
            else:
                kind = 'other_geometry_positive'
            kinds.append(kind)
            if kind != 'unsupported_geometry_gt':
                positives.append(record(row, box, 1, kind))
        inventory.append(dict(source_id=row['id'], gt_kinds=kinds))
        if (index+1) % 500 == 0:
            print('AUDITED', index+1, flush=True)
    selected = []
    counts = {}
    for split in GAMES:
        hard = [r for r in positives if r['split'] == split and r['context_type'] != 'green_positive']
        green = [r for r in positives if r['split'] == split and r['context_type'] == 'green_positive']
        if len(green) < len(hard):
            raise ValueError('Insufficient green GT to match every hard positive')
        selected.extend(hard + round_robin(green, len(hard)))
        counts[split] = dict(Counter(r['context_type'] for r in hard + round_robin(green, len(hard))))
        counts[split]['selected_positive'] = 2*len(hard)
    if min(counts[s].get('non_green_white_positive', 0) for s in GAMES) < 50:
        raise ValueError('Insufficient strict non-green GT')
    report = dict(source_manifest_sha256=SOURCE_SHA, seed=42, source_images=len(rows),
                  source_split={'train_games': [4, 6], 'validation_games': [9]}, counts=counts,
                  positive_policy='ALL provider GT with 3..36px width/height and aspect .4..2.5; every non-green-white and other/ambiguous geometry-valid GT context; equal-size green sample by split. OTHER can contain occlusion or box offsets and is not a verified dark-ball subset. Unsupported GT always retained in exclusion distance lists.',
                  negative_policy='Future 019 detector at960/1280, confidence .05; geometry-valid, NOT valid_ball, center >max(40,3*maxGTside) and IoU<.1 to EVERY GT; <=4 distinct/frame; <=3x positives by deterministic sequence/frame round-robin.',
                  crop=dict(source_context=[64,64], output_shape=[96,96,3], order='BGR',
                            border='cv2.BORDER_REFLECT_101', resize='cv2.INTER_LINEAR'),
                  script_sha256=digest(Path(__file__)))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT/'audit.json', report)
    write_json(OUTPUT/'source_context_inventory.json', inventory)
    write_json(OUTPUT/'selected_positives.json', selected)
    print(json.dumps(report, indent=2), flush=True)
    return report


def mining_plan(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    completion_path = checkpoint.parents[2]/'trained_checkpoint.json'
    completion = read_json(completion_path)
    checkpoint_sha = digest(checkpoint)
    if completion.get('sha256') != checkpoint_sha or completion.get('manifest_sha256') != SOURCE_SHA:
        raise ValueError('019 detector completion hash or source manifest mismatch')
    if (completion_path.parent/completion['checkpoint']).resolve() != checkpoint:
        raise ValueError('Checkpoint is not the validation-selected completed019 detector')
    return dict(source_manifest_sha256=SOURCE_SHA, detector_checkpoint=str(checkpoint.resolve()),
                detector_sha256=checkpoint_sha, detector_completion_sha256=digest(completion_path), scales=[960,1280], confidence=.05,
                geometry={'min_side': 3, 'max_side': 36, 'min_aspect': .4, 'max_aspect': 2.5},
                per_frame_limit=4, negative_must_fail_valid_ball=True,
                minimum_center_distance=20, maximum_distinct_iou=.1,
                gt_distance='>max(40,3*maxGTside)', gt_iou='<.1',
                splits={'train': [4,6], 'val': [9]}, script_sha256=digest(Path(__file__)))


def load_harvest():
    path = OUTPUT/'raw_harvest.jsonl'
    result = {}
    if not path.exists():
        return result
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row['source_id'] in result:
            raise ValueError('Duplicate harvested frame')
        result[row['source_id']] = row
    return result


def mine(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError('Completed local 019 detector required; no downloading')
    if (OUTPUT/'data/patches.npz').exists():
        raise FileExistsError('Completed patch dataset preserved')
    if not (OUTPUT/'selected_positives.json').exists():
        audit()
    rows = sources()
    plan = mining_plan(checkpoint)
    path = OUTPUT/'mining_plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Mining plan changed; existing harvest preserved')
    write_json(path, plan)
    completed = load_harvest()
    # These imports are intentionally inside the explicit GPU command only.
    from experiments.ball import run_ball_pilot as runtime
    from ultralytics import YOLO
    device = runtime.choose_device()
    detector = YOLO(str(checkpoint))
    if str(detector.names.get(0, '')).lower() not in ('ball', 'sports ball'):
        raise ValueError('Detector class0 must represent ball')
    with (OUTPUT/'raw_harvest.jsonl').open('a', encoding='utf-8') as stream:
        for index, row in enumerate(rows):
            if row['id'] in completed:
                if completed[row['id']]['source_sha256'] != row['sha256']:
                    raise ValueError('Resumed source hash changed')
                continue
            image = load_image(row)
            candidates = []
            for size in (960,1280):
                prediction = detector.predict(image, classes=[0], conf=.05, imgsz=size,
                                              device=device, verbose=False)[0].boxes
                for box, confidence in zip(prediction.xyxy.cpu().tolist(), prediction.conf.cpu().tolist()):
                    if negative_candidate(image, box, row['bboxes']):
                        candidates.append(dict(bbox=box, confidence=float(confidence), imgsz=size))
            candidates.sort(key=lambda r: (-r['confidence'], *r['bbox'], r['imgsz']))
            distinct = []
            for candidate in candidates:
                if any(math.dist(center(candidate['bbox']), center(other['bbox'])) < 20
                       or iou(candidate['bbox'], other['bbox']) >= .1 for other in distinct):
                    continue
                distinct.append(candidate)
                if len(distinct) == 4:
                    break
            negatives = [record(row, r['bbox'], 0, 'hard_negative', detector_confidence=r['confidence'],
                                detector_imgsz=r['imgsz'], detector_sha256=plan['detector_sha256'],
                                known_gt_boxes=row['bboxes']) for r in distinct]
            item = dict(source_id=row['id'], source_sha256=row['sha256'], negatives=negatives)
            stream.write(json.dumps(item, separators=(',', ':'))+'\n')
            stream.flush()
            completed[row['id']] = item
            if (index+1) % 100 == 0:
                print('MINED', index+1, '/', len(rows), 'negative_count', sum(len(r['negatives']) for r in completed.values()), flush=True)
    write_json(OUTPUT/'harvest_complete.json', dict(source_images=len(completed),
               source_manifest_sha256=SOURCE_SHA, raw_harvest_sha256=digest(OUTPUT/'raw_harvest.jsonl'),
               mining_plan_sha256=digest(path), detector_sha256=plan['detector_sha256']))
    return finalize()


def finalize(destination=None, negative_override=None, extra_provenance=None):
    destination = OUTPUT/'data' if destination is None else Path(destination)
    if (destination/'patches.npz').exists():
        raise FileExistsError('Completed patch dataset preserved')
    rows = sources()
    by_id = {r['id']: r for r in rows}
    harvested = load_harvest()
    completion = read_json(OUTPUT/'harvest_complete.json')
    if set(harvested) != set(by_id) or completion['raw_harvest_sha256'] != digest(OUTPUT/'raw_harvest.jsonl'):
        raise ValueError('Mining harvest incomplete or changed')
    positives = read_json(OUTPUT/'selected_positives.json')
    selected = list(positives)
    all_negatives = ([r for item in harvested.values() for r in item['negatives']]
                     if negative_override is None else list(negative_override))
    counts = {}
    for split in GAMES:
        positive = [r for r in positives if r['split'] == split]
        mined = [r for r in all_negatives if r['split'] == split]
        retained = round_robin(mined, 3*len(positive))
        if split == 'val' and len(retained) < 100:
            raise ValueError('At least100validation hard negatives required; no final NPZ')
        selected.extend(retained)
        counts[split] = dict(positive=len(positive), mined_hard_negative=len(mined), retained_hard_negative=len(retained),
                             context_counts=dict(Counter(r['context_type'] for r in positive)))
    if len(selected) > 10000:
        raise ValueError('Patch memory budget exceeded')
    by_source = defaultdict(list)
    for r in selected:
        if r['source_sha256'] != by_id[r['source_id']]['sha256'] or int(r['game']) not in GAMES[r['split']]:
            raise ValueError('Selected patch source leak')
        by_source[r['source_id']].append(r)
    entries = []
    for source_id, records in by_source.items():
        row = by_id[source_id]
        image = load_image(row)
        for r in records:
            if r['label'] == 0 and not negative_candidate(image, r['bbox'], row['bboxes']):
                raise ValueError('Harvested negative no longer meets GT exclusion')
            if r['label'] == 1 and r['bbox'] not in row['bboxes']:
                raise ValueError('Positive patch not provider GT')
            if not geometry_valid(r['bbox'], image.shape):
                raise ValueError('Selected patch geometry invalid')
            patch = crop_patch(image, r['bbox'])
            entries.append((patch, dict(r, patch_sha256=hashlib.sha256(patch.tobytes()).hexdigest())))
    rng = np.random.default_rng(42)
    entries = [entries[int(i)] for i in rng.permutation(len(entries))]
    pixels = np.stack([p for p, r in entries]).astype(np.uint8, copy=False)
    records = [dict(r, patch_index=i) for i, (_,r) in enumerate(entries)]
    destination.mkdir(parents=True, exist_ok=True)
    with (destination/'patches.npz').open('xb') as stream:
        np.savez_compressed(stream, patches=pixels,
                            labels=np.asarray([r['label'] for r in records],np.uint8),
                            games=np.asarray([r['game'] for r in records],np.uint8),
                            splits=np.asarray([0 if r['split']=='train' else 1 for r in records],np.uint8),
                            kinds=np.asarray([KIND_IDS[r['context_type']] for r in records],np.uint8))
    manifest = dict(source_manifest_sha256=SOURCE_SHA, records=records, kind_ids=KIND_IDS,
                    split_ids={'train':0,'val':1}, detector_sha256=completion['detector_sha256'],
                    selected_positives_sha256=digest(OUTPUT/'selected_positives.json'),
                    mining_plan_sha256=digest(OUTPUT/'mining_plan.json'),
                    raw_harvest_sha256=completion['raw_harvest_sha256'])
    if extra_provenance is not None:
        manifest['negative_pruning'] = extra_provenance
    write_json(destination/'manifest.json', manifest)
    summary = dict(total_patches=len(records), source_images=len(rows), counts=counts,
                   npz_sha256=digest(destination/'patches.npz'), manifest_sha256=digest(destination/'manifest.json'),
                   source_manifest_sha256=SOURCE_SHA, script_sha256=digest(Path(__file__)),
                   detector_sha256=completion['detector_sha256'], missing_gt_never_negative=True,
                   minimum_validation_negatives=100, production_enabled=False)
    if extra_provenance is not None:
        summary['negative_pruning'] = extra_provenance
    write_json(destination/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def safe_gt_distance(box, truths):
    """Conservative exclusion also applies to neighboring-frame annotations."""
    if not truths:
        return False
    return all(math.dist(center(box),center(gt))>max(40.,3*max(gt[2]-gt[0],gt[3]-gt[1]))
               and iou(box,gt)<.1 for gt in truths)


def prune_adjacent_gt():
    """Keep raw harvest unchanged; create a NEW temporally protected dataset."""
    destination=OUTPUT/'pruned'
    if (destination/'data').exists():
        raise FileExistsError('Existing pruned dataset preserved')
    rows=sources();by_id={r['id']:r for r in rows}
    harvested=load_harvest();completion=read_json(OUTPUT/'harvest_complete.json')
    if set(harvested)!=set(by_id) or completion['raw_harvest_sha256']!=digest(OUTPUT/'raw_harvest.jsonl'):
        raise ValueError('Raw mining harvest incomplete or changed')
    catalog={r['name']:r for r in read_json(SOURCE/'metadata/catalog.json')}
    metadata_hashes={};truths={}
    for sequence,item in catalog.items():
        path=SOURCE/'metadata'/sequence/'gt.txt';metadata_hashes[sequence]=digest(path)
        table=defaultdict(list);ball_ids=set(item['ball_ids'])
        for fields in csv.reader(path.read_text(encoding='utf-8').splitlines()):
            if int(fields[1]) not in ball_ids:
                continue
            x,y,w,h=map(float,fields[2:6])
            if not all(math.isfinite(v) for v in (x,y,w,h)) or min(w,h)<=0:
                continue
            table[int(fields[0])].append([x,y,x+w,y+h])
        truths[sequence]=table
    plan=dict(schema='adjacent_provider_gt_negative_pruning_019',source_manifest_sha256=SOURCE_SHA,
        raw_harvest_sha256=completion['raw_harvest_sha256'],mining_plan_sha256=digest(OUTPUT/'mining_plan.json'),
        selected_positives_sha256=digest(OUTPUT/'selected_positives.json'),provider_gt_metadata_sha256=metadata_hashes,
        offsets=[-1,0,1],policy='Protect EVERY provider ball GT from same sequence atn-1,n,n+1; center distance must remain >max(40,3*GTmaxside),IoU<.1 for all. No GT shift or positive/image changes. Raw harvest preserved.',
        script_sha256=digest(Path(__file__)),additional_gpu_inference=False)
    write_json(destination/'pruning_plan.json',plan)
    kept=[];removed=[];counts={}
    for row in rows:
        n=row['source_frame'];nearby=[]
        for f in (n-1,n,n+1):
            for raw in truths[row['sequence']].get(f,[]):
                box=[max(0.,raw[0]),max(0.,raw[1]),min(float(row['width']),raw[2]),min(float(row['height']),raw[3])]
                if box[2]>box[0] and box[3]>box[1]:nearby.append(dict(provider_frame=f,bbox=box))
        if not nearby:
            raise ValueError('Current provider-positive frame has no exclusion truth')
        for candidate in harvested[row['id']]['negatives']:
            if safe_gt_distance(candidate['bbox'],[item['bbox'] for item in nearby]):
                kept.append(candidate)
            else:
                protected=[item for item in nearby if not safe_gt_distance(candidate['bbox'],[item['bbox']])]
                removed.append(dict(candidate,excluded_by=protected))
    for split in GAMES:
        counts[split]=dict(before=sum(len(harvested[r['id']]['negatives']) for r in rows if r['split']==split),
            kept=sum(r['split']==split for r in kept),removed=sum(r['split']==split for r in removed))
    if counts['val']['kept']<100:
        raise ValueError('Adjacent-GT pruning leaves fewer than100validation negatives')
    write_json(destination/'filtered_negatives.json',kept)
    write_json(destination/'removed_negatives.json',removed)
    audit=dict(counts=counts,raw_harvest_sha256=completion['raw_harvest_sha256'],
        pruning_plan_sha256=digest(destination/'pruning_plan.json'),
        filtered_selection_sha256=digest(destination/'filtered_negatives.json'),
        removed_selection_sha256=digest(destination/'removed_negatives.json'),
        selected_positives_sha256=plan['selected_positives_sha256'],frozen_positives_modified=False,
        source_images_modified=False,additional_gpu_inference=False)
    write_json(destination/'pruning_audit.json',audit)
    print('ADJACENT GT PRUNING',json.dumps(audit),flush=True)
    return finalize(destination/'data',kept,audit)


def white_only_subset(arrays, records):
    """Remove only ambiguous OTHER positives; preserve every other pixel/ref."""
    required = ('patches','labels','games','splits','kinds')
    if set(required)-set(arrays) or any(len(arrays[key]) != len(records) for key in required):
        raise ValueError('Parent patch arrays do not align with manifest')
    for i, row in enumerate(records):
        if row['patch_index'] != i or int(arrays['labels'][i]) != int(row['label']):
            raise ValueError('Parent patch order or labels changed')
        if int(arrays['games'][i]) != int(row['game']) or int(arrays['splits'][i]) != (0 if row['split']=='train' else 1):
            raise ValueError('Parent patch game/split changed')
        if int(arrays['kinds'][i]) != KIND_IDS[row['context_type']]:
            raise ValueError('Parent patch context changed')
        if row['context_type'] == 'other_geometry_positive' and row['label'] != 1:
            raise ValueError('Only OTHER positive records may be removed')
    keep = [i for i, row in enumerate(records) if row['context_type'] != 'other_geometry_positive']
    removed = [i for i, row in enumerate(records) if row['context_type'] == 'other_geometry_positive']
    if not keep or not removed:
        raise ValueError('A controlled OTHER-positive ablation requires both removed and retained records')
    result_arrays = {key: np.asarray(arrays[key])[keep].copy() for key in required}
    result_arrays['parent_patch_indices'] = np.asarray(keep,np.uint32)
    result_records = [dict(records[i],parent_patch_index=i,patch_index=j) for j,i in enumerate(keep)]
    negative_before = [records[i]['source_id']+':'+str(records[i]['bbox']) for i in range(len(records)) if records[i]['label']==0]
    negative_after = [row['source_id']+':'+str(row['bbox']) for row in result_records if row['label']==0]
    if negative_before != negative_after:
        raise ValueError('Ablation changed a hard negative')
    return result_arrays,result_records,dict(removed_count=len(removed),retained_count=len(keep),
        removed_by_split=dict(Counter(records[i]['split'] for i in removed)),
        policy='Remove ONLY other_geometry_positive. Preserve all non-green-white, sampled green, and ALL hard negatives, with identical pixels, source refs, split assignments and relative order.')


def white_only_ablation(parent_data=None):
    # Dataset inspection is CPU-only; CUDA imports stay inside train()/mine().
    from experiments.integrated.train_patch_019 import inspect_dataset
    parent = OUTPUT/'pruned/data' if parent_data is None else Path(parent_data).resolve()
    if parent.resolve() != (OUTPUT/'pruned/data').resolve():
        raise ValueError('White-only must derive from the shared adjacent-GT-pruned data')
    destination = OUTPUT/'white_only/data'
    if destination.exists():
        raise FileExistsError('Existing white-only ablation preserved')
    arrays,records,*_ = inspect_dataset(parent/'patches.npz',parent/'manifest.json')
    result_arrays,result_records,description = white_only_subset(arrays,records)
    parent_manifest = read_json(parent/'manifest.json')
    destination.mkdir(parents=True)
    with (destination/'patches.npz').open('xb') as stream:
        np.savez_compressed(stream,**result_arrays)
    description.update(parent_dataset_sha256=digest(parent/'patches.npz'),
        parent_manifest_sha256=digest(parent/'manifest.json'),
        parent_summary_sha256=digest(parent/'summary.json'),
        source_manifest_sha256=SOURCE_SHA,script_sha256=digest(Path(__file__)),
        purpose='Training-only controlled label-quality ablation selected solely by game9 validation; no evaluation footage used.')
    manifest=dict(parent_manifest,records=result_records,ablation=description)
    write_json(destination/'manifest.json',manifest)
    counts={}
    for split in GAMES:
        values=[r for r in result_records if r['split']==split]
        counts[split]=dict(positive=sum(r['label']==1 for r in values),
            retained_hard_negative=sum(r['label']==0 for r in values),
            context_counts=dict(Counter(r['context_type'] for r in values)))
    summary=dict(total_patches=len(result_records),counts=counts,
        npz_sha256=digest(destination/'patches.npz'),manifest_sha256=digest(destination/'manifest.json'),
        source_manifest_sha256=SOURCE_SHA,detector_sha256=parent_manifest['detector_sha256'],
        ablation=description,script_sha256=digest(Path(__file__)),production_enabled=False)
    write_json(destination/'summary.json',summary)
    inspect_dataset(destination/'patches.npz',destination/'manifest.json')
    print(json.dumps(summary,indent=2),flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit','mine','finalize','prune','white-only'])
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--parent-data',type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.command == 'mine':
        if args.checkpoint is None:
            parser.error('mine requires --checkpoint')
        mine(args.checkpoint)
    elif args.command == 'white-only':
        white_only_ablation(args.parent_data)
    else:
        {'audit':audit, 'finalize':finalize, 'prune':prune_adjacent_gt}[args.command]()
