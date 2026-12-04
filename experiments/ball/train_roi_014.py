"""Build disjoint measured-search crops and train a dedicated ROI checkpoint.

This checkpoint is separate from all global detectors. Test images are used
only for hash exclusion; no test annotation files enter preparation or training.
"""
import math
from pathlib import Path
import random
import re

import yaml

from . import run_ball_pilot as p


SEED = 42
VALIDATION_SEED = 43
CROP_SIZE = 512
JITTER = 96
POSITIVE_TRAIN_COUNT = 200
MAX_NEGATIVE_TRAIN_COUNT = 90


def read_boxes(label_path, width, height):
    boxes = []
    for line in label_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or values[0] != 0 or not all(map(math.isfinite, values)):
            raise ValueError(f'Invalid ball label: {label_path}')
        _, cx, cy, bw, bh = values
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f'Invalid normalized geometry: {label_path}')
        boxes.append([(cx-bw/2)*width, (cy-bh/2)*height,
                      (cx+bw/2)*width, (cy+bh/2)*height])
    return boxes


def crop_bounds(width, height, rng, anchor=None):
    if width < CROP_SIZE or height < CROP_SIZE:
        raise ValueError('A fixed 512-pixel crop must fit inside the source image')
    if anchor is None:
        left = rng.randint(0, width-CROP_SIZE)
        top = rng.randint(0, height-CROP_SIZE)
        jitter = None
    else:
        dx, dy = rng.randint(-JITTER, JITTER), rng.randint(-JITTER, JITTER)
        cx, cy = (anchor[0]+anchor[2])/2, (anchor[1]+anchor[3])/2
        left = max(0, min(width-CROP_SIZE, round(cx-CROP_SIZE/2+dx)))
        top = max(0, min(height-CROP_SIZE, round(cy-CROP_SIZE/2+dy)))
        jitter = [dx, dy]
    return [left, top, left+CROP_SIZE, top+CROP_SIZE], jitter


def transform_boxes(boxes, crop):
    left, top, right, bottom = crop
    result = []
    for x1, y1, x2, y2 in boxes:
        if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
            raise ValueError('Invalid source box')
        x1, y1, x2, y2 = max(x1, left), max(y1, top), min(x2, right), min(y2, bottom)
        if x2 <= x1 or y2 <= y1:
            continue
        result.append([(x1+x2-2*left)/(2*CROP_SIZE),
                       (y1+y2-2*top)/(2*CROP_SIZE),
                       (x2-x1)/CROP_SIZE, (y2-y1)/CROP_SIZE])
    return result


def source_group(path, sequence_groups):
    match = re.search(r'SNMOT-\d+', path.stem)
    if match and match.group(0) in sequence_groups:
        return sequence_groups[match.group(0)]
    if path.stem.startswith('match_'):
        return 'local_source_compilation'
    return 'reviewed_train_unmapped_source'


def main():
    output = p.WORK / 'pilot_014_roi'
    if output.exists():
        raise FileExistsError('Preserve the existing ROI experiment before rerunning')
    expanded = p.WORK / 'pilot_008_expanded/development'
    reviewed = p.WORK / 'pilot_006_reviewed/development'
    expansion_path = p.WORK / 'pilot_008_expanded/expansion.json'
    expansion = p.read_json(expansion_path)
    # This registry supplies group names only, restricted to train/validation rows.
    registry_path = p.ROOT / 'outputs/ball_dataset/soccernet_multigame_002/manifest.json'
    registry = p.read_json(registry_path)
    sequence_groups = {row['sequence']: row['source_group'] for row in registry['frames']
                       if row['split'] in ('train', 'val')}
    sequence_groups.update({row['sequence']: row['source_group'] for row in expansion['frames']})
    excluded_hashes, excluded_counts = set(), {}
    for sequence in (187, 149):
        image_dir = p.ROOT / f'outputs/vision/provider_validation_{sequence}/images'
        files = sorted(image_dir.glob('*.jpg'))
        if not files:
            raise FileNotFoundError(f'Test exclusion images unavailable: {image_dir}')
        hashes = {p.digest(path) for path in files}
        excluded_hashes.update(hashes)
        excluded_counts[str(sequence)] = len(hashes)
    original_train = sorted((reviewed/'images/train').glob('*.jpg'))
    validation_images = sorted((reviewed/'images/val').glob('*.jpg'))
    if len(validation_images) != 71:
        raise ValueError('The fixed original validation set must contain 71 images')
    original_train_hashes = {p.digest(path) for path in original_train}
    validation_hashes = {p.digest(path) for path in validation_images}
    if original_train_hashes & validation_hashes:
        raise ValueError('Original source train/validation overlap')
    if validation_hashes & excluded_hashes:
        raise ValueError('Validation source overlaps excluded provider images')
    pool = sorted((row for row in expansion['frames']
                   if row['source_group'] in ('soccernet_game_4', 'soccernet_game_6')
                   and row.get('bboxes')), key=lambda row: row['id'])
    unique, seen = [], set()
    for row in pool:
        sha = row['sha256']
        if sha in seen or sha in excluded_hashes or sha in validation_hashes:
            continue
        seen.add(sha)
        unique.append(row)
    if len(unique) < POSITIVE_TRAIN_COUNT:
        raise ValueError('Not enough distinct eligible provider training images')
    selected = [unique[round(i*(len(unique)-1)/(POSITIVE_TRAIN_COUNT-1))]
                for i in range(POSITIVE_TRAIN_COUNT)]
    selected_hashes = {row['sha256'] for row in selected}
    negative_sources = []
    skipped_small_negative_images = []
    negative_seen = set(selected_hashes)
    for path in original_train:
        label = reviewed / 'labels/train' / (path.stem+'.txt')
        if not label.is_file():
            raise FileNotFoundError(label)
        if label.read_text(encoding='utf-8').strip():
            continue
        negative_image = p.cv2.imread(str(path))
        if negative_image is None:
            raise ValueError(f'Cannot decode reviewed negative: {path}')
        negative_height, negative_width = negative_image.shape[:2]
        if negative_width < CROP_SIZE or negative_height < CROP_SIZE:
            skipped_small_negative_images.append(dict(
                source_image=str(path.resolve()), source_image_sha256=p.digest(path),
                width=negative_width, height=negative_height,
                reason='Source smaller than the fixed 512-pixel crop; no resizing or padding'))
            continue
        sha = p.digest(path)
        if sha in negative_seen or sha in excluded_hashes or sha in validation_hashes:
            continue
        negative_seen.add(sha)
        negative_sources.append((path, label, sha))
        if len(negative_sources) == MAX_NEGATIVE_TRAIN_COUNT:
            break
    if not negative_sources:
        raise ValueError('No reviewed empty-label training negatives available')
    initial = p.WORK / 'pilot_010_medium_expanded/training/weights/best.pt'
    checkpoint = p.read_json(initial.parents[2] / 'trained_checkpoint.json')
    if p.digest(initial) != checkpoint['sha256']:
        raise ValueError('Initial ROI-training checkpoint changed')
    for split in ('train', 'val'):
        for kind in ('images', 'labels'):
            (output/'development'/kind/split).mkdir(parents=True)
    records = []
    train_rng, validation_rng = random.Random(SEED), random.Random(VALIDATION_SEED)

    def export(image_path, label_path, split, identifier, group, rng,
               provider_boxes=None, expected_hash=None, negative=False):
        image_hash, label_hash = p.digest(image_path), p.digest(label_path)
        if expected_hash is not None and image_hash != expected_hash:
            raise ValueError(f'Source image hash changed: {image_path}')
        if image_hash in excluded_hashes:
            raise ValueError('Excluded provider test image entered ROI data')
        image = p.cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f'Cannot decode source image: {image_path}')
        height, width = image.shape[:2]
        label_boxes = read_boxes(label_path, width, height)
        boxes = provider_boxes if provider_boxes is not None else label_boxes
        if provider_boxes is not None:
            if len(provider_boxes) != len(label_boxes) or any(
                    abs(a-b) > .01 for actual, supplied in zip(label_boxes, provider_boxes)
                    for a, b in zip(actual, supplied)):
                raise ValueError('Provider boxes differ from the source YOLO labels')
        if negative and boxes:
            raise ValueError('A negative crop source contains ball labels')
        if not negative and not boxes:
            raise ValueError('A positive crop source has no ball label')
        crop, jitter = crop_bounds(width, height, rng, None if negative else boxes[0])
        transformed = transform_boxes(boxes, crop)
        if not negative and not transformed:
            raise ValueError('The positive anchor fell outside its crop')
        left, top, right, bottom = crop
        pixels = image[top:bottom, left:right]
        if pixels.shape[:2] != (CROP_SIZE, CROP_SIZE):
            raise ValueError('Unexpected crop dimensions')
        # Lossless crops preserve tiny-ball pixels from the provider image.
        image_out = output/'development/images'/split/(identifier+'.png')
        label_out = output/'development/labels'/split/(identifier+'.txt')
        if not p.cv2.imwrite(str(image_out), pixels):
            raise OSError(f'Cannot save crop: {image_out}')
        label_out.write_text(''.join('0 '+' '.join(f'{value:.8f}' for value in box)+'\n'
                                     for box in transformed), encoding='utf-8')
        records.append(dict(
            split=split, image=str(image_out.relative_to(output/'development')).replace('\\', '/'),
            label=str(label_out.relative_to(output/'development')).replace('\\', '/'),
            image_sha256=p.digest(image_out), label_sha256=p.digest(label_out),
            source_image=str(image_path.resolve()), source_label=str(label_path.resolve()),
            source_image_sha256=image_hash, source_label_sha256=label_hash,
            source_width=width, source_height=height, crop=crop, jitter=jitter,
            source_group=group, provider_game_id=group.removeprefix('soccernet_game_')
            if group.startswith('soccernet_game_') else None,
            positive=not negative, annotated_source_boxes=boxes, normalized_crop_boxes=transformed,
        ))

    for row in selected:
        image = expanded / row['image']
        label = expanded / 'labels/train' / (image.stem+'.txt')
        export(image, label, 'train', 'provider_'+row['id'], row['source_group'], train_rng,
               provider_boxes=row['bboxes'], expected_hash=row['sha256'])
    for index, (image, label, sha) in enumerate(negative_sources):
        export(image, label, 'train', f'negative_{index:03}_{image.stem}',
               source_group(image, sequence_groups), train_rng, expected_hash=sha, negative=True)
    for image in validation_images:
        label = reviewed / 'labels/val' / (image.stem+'.txt')
        export(image, label, 'val', 'validation_'+image.stem,
               source_group(image, sequence_groups), validation_rng)
    train_sources = {row['source_image_sha256'] for row in records if row['split']=='train'}
    val_sources = {row['source_image_sha256'] for row in records if row['split']=='val'}
    if train_sources & val_sources or (train_sources | val_sources) & excluded_hashes:
        raise ValueError('Final ROI source split audit failed')
    cropped_train = {row['image_sha256'] for row in records if row['split']=='train'}
    cropped_val = {row['image_sha256'] for row in records if row['split']=='val'}
    if cropped_train & cropped_val:
        raise ValueError('ROI image train/validation overlap')
    data_path = output / 'development/data.yaml'
    data_path.write_text(yaml.safe_dump(dict(path=str((output/'development').resolve()),
                                            train='images/train', val='images/val', names={0:'ball'})),
                         encoding='utf-8')
    p.write_json(output/'split.json', dict(
        seed=SEED, validation_seed=VALIDATION_SEED, crop_size=CROP_SIZE, jitter_pixels=JITTER,
        selected_positive_train_images=POSITIVE_TRAIN_COUNT,
        reviewed_negative_train_images=len(negative_sources), validation_images=len(validation_images),
        skipped_small_reviewed_negative_count=len(skipped_small_negative_images),
        skipped_small_reviewed_negative_images=skipped_small_negative_images,
        expansion_manifest_sha256=p.digest(expansion_path), group_registry_sha256=p.digest(registry_path),
        provider_training_games=['4', '6'], excluded_provider_image_hash_counts=excluded_counts,
        source_train_validation_overlap=0, crop_train_validation_overlap=0,
        original_reviewed_train_images=len(original_train), original_reviewed_validation_images=len(validation_images),
        frames=records,
        policy='200 fixed evenly spaced unique positive images from provider training games4/6; '
               'up to90 original reviewed empty-label train images; original71 positive validation images. '
               'Only source image hashes from test sequences187/149 are used for exclusion; test labels never enter training.',
    ))
    training = dict(data=str(data_path), epochs=4, imgsz=960, batch=4, device=0, workers=0,
                    amp=False, freeze=10, optimizer='AdamW', lr0=.0005, warmup_epochs=0,
                    mosaic=0, scale=.15, patience=0, plots=False, seed=SEED,
                    project=str(output), name='training', verbose=False)
    p.write_json(output/'experiment.json', dict(
        initial_model=str(initial.resolve()), initial_model_sha256=checkpoint['sha256'],
        training=training, script_sha256=p.digest(Path(__file__).resolve()),
        dataset_yaml_sha256=p.digest(data_path),
        purpose='Dedicated measured-ROI detector; existing global checkpoints remain separate.',
        default_promoted=False,
    ))
    print('ROI data ready:', len(train_sources), 'training /', len(val_sources), 'validation', flush=True)
    detector = p.YOLO(str(initial))
    detector.train(**training)
    best = output / 'training/weights/best.pt'
    if not best.is_file():
        raise FileNotFoundError('ROI training produced no best checkpoint')
    p.write_json(output/'trained_checkpoint.json', dict(
        checkpoint='training/weights/best.pt', sha256=p.digest(best), seed=SEED,
        epochs=4, default_promoted=False,
        limits='Dedicated ROI-adapted medium checkpoint. Evaluate using the fixed measured-ROI gating '
               'before use; it does not replace either existing global detector.',
    ))


if __name__ == '__main__':
    main()
