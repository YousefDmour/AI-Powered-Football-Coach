"""Prepare a manually reviewed batch of difficult SoccerNet training frames."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from project_paths import PROJECT_ROOT
from vision.ball_dataset import write_json
from .soccernet_source import DATASET, REVISION, SIZES, URL_ROOT, RemoteZip, load_entry, parse_ini

OUT = PROJECT_ROOT / 'outputs/ball_dataset/targeted_001'
HOLDOUT = OUT.with_name('targeted_holdout_001')
CHALLENGE = 'challenge2023'
SIZES[CHALLENGE] = 5311510942
HOLDOUT_SEQUENCE = 'SNMOT-013'
CLIPS = {'4': (64, 65, 70, 74), '6': (101, 104, 108, 112)}


def plan(game, sequence, entries):
    prefix = f'train/{sequence}'
    info = parse_ini(load_entry('train', entries[f'{prefix}/gameinfo.ini']))
    if info['gameID'] != game:
        raise ValueError(f'Unexpected match for {sequence}')
    seq = parse_ini(load_entry('train', entries[f'{prefix}/seqinfo.ini']))
    width, height, fps, length = (int(seq[k]) for k in ('imWidth', 'imHeight', 'frameRate', 'seqLength'))
    classes = {int(k.removeprefix('trackletid_')): v.split(';')[0].strip().lower()
               for k, v in info.items() if k.startswith('trackletid_')}
    balls, feet = defaultdict(list), defaultdict(list)
    data = load_entry('train', entries[f'{prefix}/gt/gt.txt']).decode('utf-8-sig')
    for frame, track, x, y, w, h, *_ in csv.reader(data.splitlines()):
        number, label = int(frame), classes.get(int(track), '')
        x, y, w, h = map(float, (x, y, w, h))
        if label == 'ball':
            box = [max(0, x), max(0, y), min(width, x+w), min(height, y+h)]
            if box[0] < box[2] and box[1] < box[3]:
                balls[number].append(box)
        elif label.startswith(('player', 'goalkeeper')):
            feet[number].append((x+w/2, y+h))
    boxes = {number: values[0] for number, values in balls.items() if len(values) == 1}
    centers = {f: ((x+right)/2, (y+bottom)/2) for f, (x,y,right,bottom) in boxes.items()}
    eligible = sorted(boxes)
    small = sorted(eligible, key=lambda f: max(boxes[f][2]-boxes[f][0], boxes[f][3]-boxes[f][1]))
    near = sorted((f for f in eligible if feet[f]),
                  key=lambda f: min(math.dist(centers[f], point) for point in feet[f]))
    fast = sorted((f for f in eligible if f-1 in centers and f+1 in centers),
                  key=lambda f: -math.dist(centers[f-1], centers[f+1]))
    gap = [f for f in range(fps, length-fps) if all(n not in balls for n in range(f-8, f+9))]
    chosen = {}

    def select(ranked, reason, count):
        for frame in ranked:
            if all(abs(frame-other) >= 20 for other in chosen):
                chosen[frame] = reason
                count -= 1
                if not count:
                    break

    select(small, 'small_box', 2)
    select(near, 'near_feet', 2)
    select(fast, 'fast_motion_check_for_blur', 1)
    select(sorted(gap, key=lambda f: abs(f-length/2)), 'visibility_gap', 1)
    if len(chosen) < 6:
        select(eligible, 'additional_visible', 6-len(chosen))
    if len(chosen) != 6:
        raise ValueError(f'Too few distinct candidate frames for {sequence}')
    return [(entries[f'{prefix}/img1/{number:06}.jpg'], {
        'id': f'{sequence}_{number:06}', 'image': f'images/{sequence}_{number:06}.jpg',
        'source_frame': number, 'time_seconds': round((number-1)/fps, 3),
        'source_group': f'soccernet_game_{game}', 'sequence': sequence, 'width': width, 'height': height,
        'selection': reason, 'reference_bbox': boxes.get(number),
    }) for number, reason in sorted(chosen.items())]


def fetch(job):
    split, entry, row = job
    data = load_entry(split, entry)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (row['height'], row['width']):
        raise ValueError(f"Bad source image: {row['id']}")
    row['sha256'] = hashlib.sha256(data).hexdigest()
    return data, row


def training_batch():
    if OUT.exists():
        raise FileExistsError(OUT)
    with zipfile.ZipFile(RemoteZip(f'{URL_ROOT}/train.zip', SIZES['train'])) as archive:
        entries = {item.filename: item for item in archive.infolist()}
    clips = [(game, f'SNMOT-{number:03}') for game, numbers in CLIPS.items() for number in numbers]
    with ThreadPoolExecutor(12) as pool:
        jobs = [job for result in pool.map(lambda clip: plan(*clip, entries), clips) for job in result]
        if sum(entry.compress_size+1024 for entry, _ in jobs) > 25_000_000:
            raise ValueError('Image download exceeds batch budget')
        results = list(pool.map(fetch, [('train', entry, row) for entry, row in jobs]))
    publish(OUT, results, 'Training only. Games 4 and 6. Provider boxes are optional review hints.')


def holdout_batch():
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    with zipfile.ZipFile(RemoteZip(f'{URL_ROOT}/{CHALLENGE}.zip', SIZES[CHALLENGE])) as archive:
        entries = {item.filename: item for item in archive.infolist()}
    prefix = f'{CHALLENGE}/{HOLDOUT_SEQUENCE}'
    info = parse_ini(load_entry(CHALLENGE, entries[f'{prefix}/seqinfo.ini']))
    width, height, fps, length = (int(info[k]) for k in ('imWidth', 'imHeight', 'frameRate', 'seqLength'))
    if fps != 25 or length < 400:
        raise ValueError('Unexpected holdout sequence format')
    jobs = []
    for number in range(301, 401):
        identifier = f'{HOLDOUT_SEQUENCE}_{number:06}'
        jobs.append((CHALLENGE, entries[f'{prefix}/img1/{number:06}.jpg'], {
            'id': identifier, 'image': f'images/{identifier}.jpg', 'source_frame': number,
            'time_seconds': round((number-1)/fps, 3), 'width': width, 'height': height, 'fps': fps,
            'source_group': f'soccernet_{CHALLENGE}_{HOLDOUT_SEQUENCE}',
            'sequence': HOLDOUT_SEQUENCE,
        }))
    if sum(entry.compress_size+1024 for _, entry, _ in jobs) > 50_000_000:
        raise ValueError('Image download exceeds holdout budget')
    with ThreadPoolExecutor(14) as pool:
        results = list(pool.map(fetch, jobs))
    training = json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    if {row['sha256'] for row in training['frames']} & {row['sha256'] for _, row in results}:
        raise ValueError('Holdout image duplicates a training image')
    publish(HOLDOUT, results, 'Evaluation only. Official challenge split. Label before any model predictions.')


def publish(output, results, split_policy):
    frames = [row for _, row in results]
    if len({row['sha256'] for row in frames}) != len(frames):
        raise ValueError('Duplicate source images')
    digest = hashlib.sha256(json.dumps(frames, sort_keys=True).encode()).hexdigest()
    manifest = {'schema_version': 1, 'batch_id': digest[:20], 'source': DATASET,
                'source_sha256': digest, 'revision': REVISION, 'source_family': DATASET,
                'split_policy': split_policy,
                'frames': frames}
    (output/'images').mkdir(parents=True)
    for data, row in results:
        (output/row['image']).write_bytes(data)
    write_json(output/'manifest.json', manifest)
    web = PROJECT_ROOT/'vision/ball_labeler'
    for name in ('index.html', 'app.js', 'style.css'):
        shutil.copyfile(web/name, output/name)
    print(f"{manifest['batch_id']}: {len(frames)} images", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('train', 'holdout'))
    {'train': training_batch, 'holdout': holdout_batch}[parser.parse_args().split]()
