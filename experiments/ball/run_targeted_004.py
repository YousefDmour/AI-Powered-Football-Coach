"""Train on reviewed difficult frames and compare with the prior detector."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from vision.ball_dataset import import_review, validate_review
from . import run_continuous_001 as bench
from . import run_hard_negatives_001 as prior
from .run_tracking_gate_audit import BATCHES

pilot = bench.pilot
DATA = pilot.ROOT / 'outputs/ball_dataset'
BATCH = DATA / 'targeted_001'
HOLDOUT = DATA / 'targeted_holdout_001'
RUN = pilot.WORK / 'pilot_004_targeted'
MODES = ('hard_negative_baseline', 'targeted_candidate')
COUNTS = ('visible', 'correct', 'wrong', 'missed', 'reviewed_negative', 'false_marks', 'uncertain', 'raw_correct')


def reviewed_frames(manifest, review):
    labels, skipped = validate_review(manifest, review)
    if len(labels) + len(skipped) != len(manifest['frames']) or any(
            row['status'] == 'pending' for row in review['annotations'].values()):
        raise ValueError('Finish reviewing all frames, using uncertain when needed')
    if not any(labels.values()):
        raise ValueError('The review must contain visible balls')
    return labels, skipped


def prepare(review_path, *, batch_dir=BATCH, run_dir=RUN, extra_holdout_hashes=()):
    if run_dir.exists():
        raise FileExistsError(run_dir)
    manifest_path = batch_dir/'manifest.json'
    manifest = pilot.read_json(manifest_path)
    review = json.loads(review_path.read_text(encoding='utf-8-sig'))
    labels, skipped = reviewed_frames(manifest, review)
    holdout_path = HOLDOUT/'manifest.json'
    reserved = pilot.read_json(holdout_path)['frames']
    holdout_hashes = {frame['sha256'] for frame in reserved} | set(extra_holdout_hashes)

    original = prior.RUN/'development'
    earlier = pilot.read_json(prior.PRIOR/'split.json')['development']
    old_negatives = pilot.read_json(prior.RUN/'negative_examples.json')['examples']
    empty_label_sha = hashlib.sha256(b'').hexdigest()
    records = earlier + [
        {'split': 'train', 'image': f"hardneg_{item['source']}.jpg",
         'image_sha256': item['image_sha256'], 'label_sha256': empty_label_sha}
        for item in old_negatives
    ]
    old_hashes = {item['image_sha256'] for item in records}
    old_hashes.update(item['source_sha256'] for item in old_negatives)
    if old_hashes & holdout_hashes:
        raise ValueError('Previous training data overlaps the reserved sequence')
    jobs = []
    for record in records:
        split, name = record['split'], record['image']
        image = original/'images'/split/name
        label = original/'labels'/split/f'{image.stem}.txt'
        if (pilot.digest(image) != record['image_sha256']
                or pilot.digest(label) != record['label_sha256']):
            raise ValueError(f'Previous training data changed: {name}')
        jobs.append((split, image, label))

    added = []
    for frame in manifest['frames']:
        if frame['id'] not in labels:
            continue
        image = batch_dir/frame['image']
        digest = pilot.digest(image)
        if (frame['source_group'] not in ('soccernet_game_4', 'soccernet_game_6')
                or digest != frame['sha256'] or digest in old_hashes | holdout_hashes):
            raise ValueError(f"Invalid training image provenance: {frame['id']}")
        old_hashes.add(digest)
        added.append(frame)
    import_review(batch_dir, review_path, run_dir/'reviewed')
    jobs += [('train', run_dir/'reviewed/images'/f"{frame['id']}.jpg",
              run_dir/'reviewed/labels'/f"{frame['id']}.txt") for frame in added]
    if len({(split, image.name) for split, image, _ in jobs}) != len(jobs):
        raise ValueError('Duplicate training filename')
    destination = run_dir/'development'
    for split, image, label in jobs:
        for folder, source in (('images', image), ('labels', label)):
            path = destination/folder/split/source.name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
    data = destination/'data.yaml'
    data.write_text(pilot.yaml.safe_dump({'path': str(destination), 'train': 'images/train',
                                         'val': 'images/val', 'names': {0: 'ball'}}), encoding='utf-8')
    info = {'review_sha256': pilot.digest(review_path), 'batch_sha256': pilot.digest(manifest_path),
            'holdout_sha256': pilot.digest(holdout_path), 'added_visible': sum(bool(v) for v in labels.values()),
            'added_negative': sum(not v for v in labels.values()), 'skipped': len(skipped),
            'training_images': sum(split == 'train' for split, _, _ in jobs),
            'validation_images': sum(split == 'val' for split, _, _ in jobs)}
    return data, info


def train(review_path, *, batch_dir=BATCH, run_dir=RUN, extra_holdout_hashes=(),
          evaluation_selection_sha256=None):
    device = pilot.choose_device()
    previous = pilot.read_json(prior.RUN/'experiment.json')
    if pilot.digest(pilot.PRETRAINED) != previous['initial_weights_sha256']:
        raise ValueError('Initial weights changed')
    data, info = prepare(review_path, batch_dir=batch_dir, run_dir=run_dir,
                         extra_holdout_hashes=extra_holdout_hashes)
    if evaluation_selection_sha256 is not None:
        info['evaluation_selection_sha256'] = evaluation_selection_sha256
    args = {**previous['training'], 'data': str(data), 'device': device, 'project': str(run_dir)}
    pilot.write_json(run_dir/'experiment.json', {**info, 'training': args,
                     'initial_weights_sha256': previous['initial_weights_sha256'],
                     'design': 'Same initialization, parameters and validation data as pilot 003; add reviewed training frames.'})
    print(info, flush=True)
    started = time.perf_counter()
    pilot.YOLO(str(pilot.PRETRAINED)).train(**args)
    weights = run_dir/'training/weights/best.pt'
    pilot.write_json(run_dir/'trained_checkpoint.json', {'checkpoint': str(weights.relative_to(run_dir)),
                     'sha256': pilot.digest(weights), 'training_seconds': round(time.perf_counter()-started, 2)})


def checkpoint_configs():
    configs = []
    for name, folder in zip(MODES, (prior.RUN, RUN)):
        checkpoint = pilot.read_json(folder/'trained_checkpoint.json')
        weights = folder/checkpoint['checkpoint']
        if pilot.digest(weights) != checkpoint['sha256']:
            raise ValueError(f'Checkpoint changed: {name}')
        configs.append((name, weights, 0, 960))
    return configs


def evaluate():
    configs = checkpoint_configs()
    totals = {mode: dict.fromkeys(COUNTS, 0) for mode in MODES}
    latencies = {mode: [] for mode in MODES}
    batches = {}
    for name, (reference, model) in BATCHES.items():
        destination = RUN/f'replay_{name}'
        path = destination/'report.json'
        if not path.exists():
            bench.run(pilot.WORK/name, destination, configs)
        result = pilot.read_json(path)
        previous = pilot.read_json(pilot.WORK/reference)
        for sequence, clip in result['clips'].items():
            expected = previous['clips'][sequence]['details'][model]
            actual = clip['details'][MODES[0]]
            for key in ('source_frame', 'state', 'x', 'y', 'visibility'):
                if [r[key] for r in actual] != [r[key] for r in expected]:
                    raise ValueError(f'Previous baseline changed: {sequence} / {key}')
        for mode in MODES:
            for key in COUNTS:
                totals[mode][key] += result['models'][mode][key]
            latencies[mode].extend(row['people_ms'] + row['ball_ms']
                                   for clip in result['clips'].values() for row in clip['details'][mode])
        batches[name] = result['models']
    for mode, times in latencies.items():
        totals[mode]['median_ms'] = round(float(bench.np.median(times)), 2)
        totals[mode]['p95_ms'] = round(float(bench.np.percentile(times, 95)), 2)
        totals[mode]['frames_within_40_ms'] = sum(ms <= 40 for ms in times)
    pilot.write_json(RUN/'development_comparison.json', {
        'scope': 'Previously evaluated sequences only.',
        'timing_scope': 'People and ball inference, candidate filters and ball tracker. Excludes I/O, scene-cut check and match analysis.',
        'totals': totals, 'batches': batches,
    })
    print('Development totals:', totals, flush=True)


def evaluate_holdout(review_path):
    configs = checkpoint_configs()
    source = HOLDOUT/'manifest.json'
    experiment = pilot.read_json(RUN/'experiment.json')
    if pilot.digest(source) != experiment['holdout_sha256']:
        raise ValueError('Reserved sequence changed after training')
    manifest = pilot.read_json(source)
    review = json.loads(review_path.read_text(encoding='utf-8-sig'))
    reviewed_frames(manifest, review)
    frames, absent = [], []
    frozen = RUN/'holdout_input'
    if frozen.exists():
        raise FileExistsError(frozen)
    original = manifest['frames']
    if [row['source_frame'] for row in original] != list(range(301,401)):
        raise ValueError('Unexpected holdout window')
    first = original[0]
    for row in original:
        annotation = review['annotations'][row['id']]
        image = HOLDOUT/row['image']
        if pilot.digest(image) != row['sha256']:
            raise ValueError(f"Holdout image changed: {row['id']}")
        status = annotation['status']
        if status == 'not_visible':
            absent.append(row['source_frame'])
        frames.append({'source_frame': row['source_frame'], 'image': row['image'],
                       'sha256': row['sha256'], 'bbox': annotation.get('bbox'),
                       'visibility': 'visible' if status == 'visible' else 'uncertain'})
    (frozen/'images').mkdir(parents=True)
    for row in original:
        shutil.copyfile(HOLDOUT/row['image'], frozen/row['image'])
    sequence = first['sequence']
    clip = {key: first[key] for key in ('sequence', 'width', 'height', 'fps')}
    clip.update(game=first['source_group'], frames=frames)
    source_manifest = frozen/'source_manifest.json'
    pilot.write_json(source_manifest, {'dataset': manifest['source'], 'revision': manifest['revision'],
                     'batch_manifest_sha256': experiment['holdout_sha256'], 'clips': [clip]})
    pilot.write_json(frozen/'negative_review.json',
                     {'source_manifest_sha256': pilot.digest(source_manifest),
                      'review_sha256': pilot.digest(review_path),
                      'clips': {sequence: {'not_visible_frames': absent}}})
    shutil.copyfile(review_path, frozen/'review.json')
    bench.run(frozen, RUN/'holdout_comparison', configs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    train_parser = stages.add_parser('train')
    train_parser.add_argument('--review', type=Path, required=True)
    stages.add_parser('evaluate')
    test_parser = stages.add_parser('evaluate-holdout')
    test_parser.add_argument('--review', type=Path, required=True)
    options = parser.parse_args()
    if options.stage == 'train':
        train(options.review)
    elif options.stage == 'evaluate':
        evaluate()
    else:
        evaluate_holdout(options.review)
