"""Source-bound, match-separated difficult-ball dataset preparation (no training).

Run as ``python -m experiments.integrated.prepare_context_019 prepare``.
Importing this module performs no filesystem/network work or GPU initialization.
"""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
import threading
import time
from urllib.request import Request, urlopen
import zipfile
import zlib

import cv2
import numpy as np

from experiments.ball.soccernet_source import DATASET, REVISION, SIZES, URL_ROOT, RemoteZip, parse_ini
from vision.airborne_recovery import small_white_ball
from vision.ball_tracking import valid_ball

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'outputs/ball_training/context_019'
SPLITS = {'train': ['4', '6'], 'val': ['9']}
EXCLUDED = ['7', '8', '11']
NETWORK_CAP = 350_000_000
NEW_IMAGE_CAP = 1000
MIN_FRAME_DISTANCE = 10


def sha256(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


class BoundedSource:
    """Pinned ZIP members, CRC verified, with one conservative global byte cap."""
    def __init__(self):
        self.lock = threading.Lock()
        self.ledger_path = OUTPUT / 'metadata/network_ledger.json'
        previous = json.loads(self.ledger_path.read_text(encoding='utf-8')) if self.ledger_path.exists() else {}
        # The initial read-only catalog and interrupted metadata-only run were not
        # logged; reserve a conservative 20 MB overhead allowance for those.
        self.prior_allowance = previous.get('prior_metadata_allowance', 20_000_000)
        self.bytes_reserved = previous.get('reserved_bytes', self.prior_allowance)
        self.initial_reserved = self.bytes_reserved
        self.requests = previous.get('requests', 0)
        self.initial_requests = self.requests
        self.annotation_rejections = []
        self.index = self._index()

    def reserve(self, count):
        with self.lock:
            if self.bytes_reserved + count > NETWORK_CAP:
                raise ValueError('019 total bounded network budget exceeded')
            self.bytes_reserved += count
            self.requests += 1
            write_json(self.ledger_path, dict(reserved_bytes=self.bytes_reserved, requests=self.requests, prior_metadata_allowance=self.prior_allowance, byte_cap=NETWORK_CAP))

    def _index(self):
        target = OUTPUT / 'metadata/archive_index.json'
        if target.exists():
            saved = json.loads(target.read_text(encoding='utf-8'))
            if saved['dataset'] != DATASET or saved['revision'] != REVISION:
                raise ValueError('Archive index provenance changed')
            rows = saved['entries']
        else:
            stream = RemoteZip(f'{URL_ROOT}/train.zip', SIZES['train'])
            with zipfile.ZipFile(stream) as archive:
                rows = [dict(filename=i.filename, header_offset=i.header_offset,
                             compress_size=i.compress_size, file_size=i.file_size,
                             compress_type=i.compress_type, CRC=i.CRC)
                        for i in archive.infolist()]
            self.reserve(stream.bytes_read)
            write_json(target, dict(dataset=DATASET, revision=REVISION, entries=rows))
        result = {}
        for row in rows:
            info = zipfile.ZipInfo(row['filename'])
            for key, value in row.items():
                if key != 'filename':
                    setattr(info, key, value)
            result[info.filename] = info
        return result

    def read(self, name, cache=None):
        info = self.index[name]
        if cache is not None and cache.exists():
            value = cache.read_bytes()
            if len(value) != info.file_size or zlib.crc32(value) != info.CRC:
                raise ValueError(f'Cached pinned member integrity failure: {name}')
            return value
        size = info.compress_size + 1024
        for attempt in range(3):
            self.reserve(size)
            try:
                start = info.header_offset
                end = start + size - 1
                request = Request(f'{URL_ROOT}/train.zip', headers={
                    'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
                with urlopen(request, timeout=35) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZES["train"]}':
                        raise ValueError('Unexpected HTTP range response')
                    raw = response.read(size + 1)
                if len(raw) != size:
                    raise ValueError('Incomplete bounded member response')
                fields = struct.unpack('<4s5H3I2H', raw[:30])
                if fields[0] != b'PK\x03\x04' or fields[2] & 1:
                    raise ValueError('Invalid/encrypted ZIP member')
                offset = 30 + fields[-2] + fields[-1]
                value = raw[offset:offset + info.compress_size]
                if info.compress_type == zipfile.ZIP_DEFLATED:
                    value = zlib.decompress(value, -15)
                elif info.compress_type != zipfile.ZIP_STORED:
                    raise ValueError('Unsupported ZIP compression')
                if len(value) != info.file_size or zlib.crc32(value) != info.CRC:
                    raise ValueError('Pinned ZIP member integrity failure')
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_bytes(value)
                return value
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    def catalog(self):
        names = sorted(n for n in self.index if n.endswith('/gameinfo.ini'))
        def one(name):
            sequence = name.split('/')[-2]
            data = self.read(name, OUTPUT / 'metadata' / sequence / 'gameinfo.ini')
            ini = parse_ini(data)
            ids = {int(k.removeprefix('trackletid_')): v.split(';')[0].strip().lower()
                   for k, v in ini.items() if k.startswith('trackletid_')}
            ball_ids = [key for key, kind in ids.items() if kind == 'ball']
            return dict(prefix=name.removesuffix('/gameinfo.ini'), name=ini['name'],
                        game=ini['gameID'], action=ini.get('actionClass', ''),
                        ball_ids=ball_ids, object_types=ids, official_split='train')
        with ThreadPoolExecutor(max_workers=10) as pool:
            rows = [row for row in pool.map(one, names) if row['ball_ids']]
        return rows


def source_split(game):
    matches = [split for split, games in SPLITS.items() if str(game) in games]
    if len(matches) != 1 or str(game) in EXCLUDED:
        raise ValueError('Unapproved or overlapping source game')
    return matches[0]


def valid_box(box, width, height):
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError('Non-finite provider annotation')
    x, y, right, bottom = map(float, box)
    box = [max(0., x), max(0., y), min(float(width), right), min(float(height), bottom)]
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError('Non-positive provider annotation')
    return box


def load_reused():
    specifications = [(ROOT / 'outputs/ball_training/pilot_008_expanded/expansion.json', 'development'),
                      (ROOT / 'outputs/ball_dataset/soccernet_multigame_002/manifest.json', '')]
    reused = {}
    for manifest, relative in specifications:
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        manifest_sha = sha256(manifest)
        for original in saved['frames']:
            game = original['source_group'].removeprefix('soccernet_game_')
            if game not in sum(SPLITS.values(), []):
                continue
            # The 1510 expansion images are preferred; add only game9 old validation.
            if not relative and game != '9':
                continue
            if original['status'] != 'visible' or not original['bboxes']:
                continue
            row = dict(original, game=game, split=source_split(game), reused=True,
                       source_path=str(manifest.parent / relative / original['image']),
                       source_manifest=str(manifest.relative_to(ROOT)),
                       source_manifest_sha256=manifest_sha)
            reused[row['id']] = row
    return list(reused.values())


def sequence_candidates(source, row, reused_by_sequence):
    p = row['prefix']
    folder = OUTPUT / 'metadata' / row['name']
    ini = parse_ini(source.read(p + '/seqinfo.ini', folder / 'seqinfo.ini'))
    width, height, length = (int(ini[k]) for k in ('imWidth', 'imHeight', 'seqLength'))
    text = source.read(p + '/gt/gt.txt', folder / 'gt.txt').decode('utf-8-sig')
    balls, people = defaultdict(list), defaultdict(list)
    ball_ids = set(row['ball_ids'])
    for f, tid, x, y, w, h, *_ in csv.reader(text.splitlines()):
        frame, track = int(f), int(tid)
        x, y, w, h = map(float, (x, y, w, h))
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError('Non-finite provider XYWH annotation')
        if min(w, h) <= 0:
            with source.lock:
                source.annotation_rejections.append(dict(sequence=row['name'], frame=frame, track=track, reason='non_positive_provider_box', is_ball=track in ball_ids))
            continue
        # Fully out-of-image boxes are not visible annotations.
        if x + w <= 0 or y + h <= 0 or x >= width or y >= height:
            continue
        box = valid_box([x, y, x + w, y + h], width, height)
        if track in ball_ids:
            balls[frame].append(box)
        else:
            kind = row['object_types'].get(track, row['object_types'].get(str(track), ''))
            if any(kind == label or kind.startswith(label + ' ') for label in ('player', 'goalkeeper', 'referee')):
                people[frame].append(box)
    existing = set(reused_by_sequence.get(row['name'], []))
    ranked = []
    for frame, boxes in balls.items():
        if not 1 <= frame <= length or any(abs(frame - old) < MIN_FRAME_DISTANCE for old in existing):
            continue
        eligible = [b for b in boxes if 3 <= b[2]-b[0] <= 36 and 3 <= b[3]-b[1] <= 36
                    and .4 <= (b[2]-b[0])/(b[3]-b[1]) <= 2.5]
        if not eligible:
            continue
        score = -1.
        for box in eligible:
            cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
            if people[frame]:
                nearest = min(people[frame], key=lambda b: math.hypot(cx-(b[0]+b[2])/2, cy-b[3]))
                person_height = max(20., nearest[3]-nearest[1])
                elevation = (nearest[3]-cy)/person_height
                foot_distance = math.hypot(cx-(nearest[0]+nearest[2])/2, cy-nearest[3])/person_height
                proxy = elevation + .15*min(foot_distance, 3.)
            else:
                proxy = .5 - cy/height
            score = max(score, proxy)
        name = f'{p}/img1/{frame:06}.jpg'
        if name not in source.index:
            raise ValueError(f'Annotated source image missing: {name}')
        ranked.append(dict(id=f'{row["name"]}_{frame:06}', split=source_split(row['game']),
                           game=row['game'], official_split='train', sequence=row['name'],
                           action=row['action'], source_group=f'soccernet_game_{row["game"]}',
                           source_frame=frame, width=width, height=height, bboxes=boxes,
                           status='visible', reused=False, member=name, elevation_proxy=score))
    picks = []
    for candidate in sorted(ranked, key=lambda r: (-r['elevation_proxy'], r['source_frame'])):
        frame = candidate['source_frame']
        if any(abs(frame - r['source_frame']) < MIN_FRAME_DISTANCE for r in picks):
            continue
        picks.append(candidate)
    return picks


def make_plan(source, catalog, reused):
    by_sequence = defaultdict(list)
    for row in reused:
        by_sequence[row['sequence']].append(row['source_frame'])
    with ThreadPoolExecutor(max_workers=10) as pool:
        groups = list(pool.map(lambda row: sequence_candidates(source, row, by_sequence), catalog))
    selected = []
    # Fixed quotas allow substantial new game9 validation without starving diverse training.
    for split, quota in [('train', 650), ('val', 350)]:
        queues = [(group[0]['action'], group[0]['sequence'], deque(group)) for group in groups
                  if group and group[0]['split'] == split]
        queues.sort(key=lambda item: (item[0], item[1]))
        while len([r for r in selected if r['split'] == split]) < quota:
            progressed = False
            for _, _, queue in queues:
                if not queue:
                    continue
                candidate = queue.popleft()
                planned_bytes = sum(source.index[r['member']].compress_size+1024 for r in selected)
                if source.bytes_reserved + planned_bytes + source.index[candidate['member']].compress_size+1024 > NETWORK_CAP-5_000_000:
                    continue
                selected.append(candidate)
                progressed = True
                if sum(r['split'] == split for r in selected) >= quota:
                    break
            if not progressed:
                break
    if len(selected) > NEW_IMAGE_CAP:
        raise ValueError('New image count exceeded')
    return selected


def materialize(row, data=None):
    split = source_split(row['game'])
    path = OUTPUT / 'images' / split / (row['id'] + '.jpg')
    path.parent.mkdir(parents=True, exist_ok=True)
    if row['reused']:
        source = Path(row['source_path'])
        if sha256(source) != row['sha256']:
            raise ValueError('Reused image hash mismatch')
        if not path.exists():
            try:
                os.link(source, path)
            except OSError:
                shutil.copyfile(source, path)
    elif not path.exists():
        if data is None:
            raise ValueError('Downloaded bytes missing')
        path.write_bytes(data)
    digest = sha256(path)
    if row.get('sha256') and digest != row['sha256']:
        raise ValueError('Materialized source hash mismatch')
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != (row['height'], row['width']):
        raise ValueError('Source image dimension mismatch')
    boxes = [valid_box(box, row['width'], row['height']) for box in row['bboxes']]
    if not boxes or row['status'] != 'visible':
        raise ValueError('Missing provider GT cannot create a negative image')
    kinds = ['green_positive' if valid_ball(image, b) else
             'non_green_positive' if small_white_ball(image, b) else 'excluded_gt' for b in boxes]
    label = OUTPUT / 'labels' / split / (row['id'] + '.txt')
    label.parent.mkdir(parents=True, exist_ok=True)
    width, height = row['width'], row['height']
    label.write_text(''.join(f'0 {(x+X)/2/width:.8f} {(y+Y)/2/height:.8f} {(X-x)/width:.8f} {(Y-y)/height:.8f}\n'
                            for x, y, X, Y in boxes), encoding='utf-8')
    return dict(row, image=str(path.relative_to(OUTPUT)).replace('\\', '/'),
                sha256=digest, bboxes=boxes, gt_kinds=kinds,
                label=str(label.relative_to(OUTPUT)).replace('\\', '/'), label_sha256=sha256(label))


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / 'manifest.json').exists():
        raise FileExistsError('Completed 019 data preserved; use verify')
    source = BoundedSource()
    catalog = source.catalog()
    counts = Counter(r['game'] for r in catalog)
    if set(counts) != {'4', '6', '9'}:
        raise ValueError(f'Unexpected official train games: {dict(counts)}')
    split = dict(dataset=DATASET, revision=REVISION, official_split='train', splits=SPLITS,
                 excluded_evaluation_games=EXCLUDED, sequence_counts=dict(counts),
                 new_image_cap=NEW_IMAGE_CAP, network_byte_cap=NETWORK_CAP,
                 minimum_source_frame_distance=MIN_FRAME_DISTANCE,
                 annotation_policy='Provider positive GT only; missing labels never negative. All annotated balls label the full source image.',
                 validation_policy='Game9 is development validation, never training gradients; games7/8/11 excluded entirely.',
                 sampling='Rank GT ball elevation relative nearest annotated person feet, greedy >=10-frame spacing, action/sequence round-robin. Proxy is not an airborne truth label.')
    frozen = OUTPUT / 'frozen_source_split.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8')) != split:
        raise ValueError('Frozen split changed')
    write_json(frozen, split)
    write_json(OUTPUT / 'metadata/catalog.json', catalog)
    print('FROZEN SPLIT', json.dumps(split), flush=True)
    reused = load_reused()
    plan_path = OUTPUT / 'new_image_plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
    else:
        plan = make_plan(source, catalog, reused)
        write_json(plan_path, plan)
    write_json(OUTPUT / 'metadata/annotation_rejections.json', source.annotation_rejections)
    print('PLAN', dict(new=len(plan), reused=len(reused), by_split=dict(Counter(r['split'] for r in plan)),
                       planned_image_bytes=sum(source.index[r['member']].compress_size+1024 for r in plan),
                       metadata_network_bytes=source.bytes_reserved), flush=True)
    result = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, row in enumerate(pool.map(materialize, reused), 1):
            result.append(row)
            if i % 250 == 0:
                print('REUSED VERIFIED', i, flush=True)
    def fetch(row):
        path = OUTPUT / 'images' / row['split'] / (row['id'] + '.jpg')
        data = None if path.exists() else source.read(row['member'])
        return materialize(row, data)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for i, row in enumerate(pool.map(fetch, plan), 1):
            result.append(row)
            if i % 50 == 0:
                print('NEW VERIFIED', i, '/', len(plan), 'network bytes', source.bytes_reserved, flush=True)
    result.sort(key=lambda r: (r['split'], int(r['game']), r['sequence'], r['source_frame']))
    if len({r['id'] for r in result}) != len(result) or len({r['sha256'] for r in result}) != len(result):
        raise ValueError('Duplicate IDs or source image hashes')
    manifest = dict(split, frames=result, source_split_sha256=sha256(frozen),
                    plan_sha256=sha256(plan_path), script_sha256=sha256(Path(__file__)))
    write_json(OUTPUT / 'manifest.json', manifest)
    (OUTPUT / 'dataset.yaml').write_text(f'path: {OUTPUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n', encoding='utf-8')
    summary = dict(total_images=len(result), new_images=len(plan), reused_images=len(reused),
                   network_bytes_this_run=source.bytes_reserved-source.initial_reserved,
                   network_reserved_bytes_total=source.bytes_reserved,
                   prior_metadata_allowance=source.prior_allowance,
                   network_requests_this_run=source.requests-source.initial_requests,
                   counts={split: dict(Counter(kind for r in result if r['split'] == split for kind in r['gt_kinds']))
                           for split in SPLITS},
                   images_by_game=dict(Counter(r['game'] for r in result)),
                   images_by_split=dict(Counter(r['split'] for r in result)),
                   manifest_sha256=sha256(OUTPUT / 'manifest.json'), script_sha256=sha256(Path(__file__)))
    write_json(OUTPUT / 'summary.json', summary)
    verify()
    print(json.dumps(summary, indent=2), flush=True)


def verify():
    manifest = json.loads((OUTPUT / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['splits'] != SPLITS or manifest['excluded_evaluation_games'] != EXCLUDED:
        raise ValueError('Manifest match split changed')
    seen, frames = {}, defaultdict(list)
    for row in manifest['frames']:
        if row['split'] != source_split(row['game']) or row['official_split'] != 'train':
            raise ValueError('Training/evaluation source leak')
        path = OUTPUT / row['image']
        if sha256(path) != row['sha256'] or sha256(OUTPUT / row['label']) != row['label_sha256']:
            raise ValueError('Image or label hash mismatch')
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (row['height'], row['width']):
            raise ValueError('Image decode or dimension mismatch')
        if not row['bboxes'] or row['status'] != 'visible':
            raise ValueError('Missing GT entered dataset')
        for box in row['bboxes']:
            valid_box(box, row['width'], row['height'])
        if row['sha256'] in seen:
            raise ValueError('Exact source overlap')
        seen[row['sha256']] = row['split']
        frames[row['sequence']].append(row['source_frame'])
    for sequence, values in frames.items():
        values.sort()
        if any(b-a < MIN_FRAME_DISTANCE for a, b in zip(values, values[1:])):
            raise ValueError(f'Insufficient source spacing: {sequence}')
    report = dict(verified_images=len(seen), verified_sequences=len(frames),
                  minimum_spacing=MIN_FRAME_DISTANCE, game_disjoint=True,
                  no_missing_gt_negatives=True, manifest_sha256=sha256(OUTPUT / 'manifest.json'))
    write_json(OUTPUT / 'verification.json', report)
    print('VERIFIED', json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'verify'])
    args = parser.parse_args()
    {'prepare': prepare, 'verify': verify}[args.command]()
