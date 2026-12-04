"""Frozen detector-019 fine-tuning; development game9 selects checkpoints only.

Run as ``python -m experiments.integrated.train_detector_019`` after GPU scheduling.
Importing this module does not train or initialize CUDA.
"""
from experiments.ball import run_ball_pilot as p  # Set local CUDA paths before torch/YOLO imports.

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
import platform
import sys
import time
import traceback

import ultralytics

DATA = p.WORK / 'context_019'
RUN = DATA / 'detector'
INITIAL = p.WORK / 'pilot_007_medium/training/weights/best.pt'
INITIAL_SHA = 'c923fb0fa6a21afdc60c878af34302d7eecba17c1c85d5fe437b26d3b7e5e47a'
MANIFEST_SHA = '5dbd7b917d5168b12d406a12f3462fc1531a98834e2ad265e59dc91d00fd203d'
SPLITS = {'train': ['4', '6'], 'val': ['9']}
EXCLUDED = ['7', '8', '11']
EXPECTED_COUNTS = {'train': 2160, 'val': 421}


def relative_file(relative, root=DATA):
    """Resolve a manifest path without permitting escape from the dataset."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f'Missing or escaping dataset file: {relative}')
    return path


def verify_dataset():
    """Recheck actual bytes and positive labels, independent of the data builder."""
    manifest_path = DATA / 'manifest.json'
    if p.digest(manifest_path) != MANIFEST_SHA:
        raise ValueError('Frozen context019 manifest changed')
    manifest = p.read_json(manifest_path)
    marker = p.read_json(DATA / 'verification.json')
    if marker['manifest_sha256'] != MANIFEST_SHA or marker['verified_images'] != 2581:
        raise ValueError('Missing or stale completed dataset verification')
    if manifest['splits'] != SPLITS or manifest['excluded_evaluation_games'] != EXCLUDED:
        raise ValueError('Unapproved train/validation/evaluation game split')
    for file, key in [('frozen_source_split.json', 'source_split_sha256'),
                      ('new_image_plan.json', 'plan_sha256')]:
        if p.digest(DATA / file) != manifest[key]:
            raise ValueError(f'Frozen source dependency changed: {file}')
    prepare = p.ROOT / 'experiments/integrated/prepare_context_019.py'
    if p.digest(prepare) != manifest['script_sha256']:
        raise ValueError('Dataset builder changed since frozen preparation')
    yaml_path = DATA / 'dataset.yaml'
    yaml = p.yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
    if (Path(yaml['path']).resolve() != DATA.resolve() or yaml.get('train') != 'images/train'
            or yaml.get('val') != 'images/val' or yaml.get('names') != {0: 'ball'}
            or set(yaml) != {'path', 'train', 'val', 'names'}):
        raise ValueError('Dataset YAML does not describe only the frozen splits')
    paths = {split: {'images': set(), 'labels': set()} for split in SPLITS}
    games, frames, hashes = defaultdict(set), defaultdict(list), {}
    ids, counts, kinds = set(), Counter(), defaultdict(Counter)
    for row in manifest['frames']:
        split, game = row['split'], str(row['game'])
        if (split not in SPLITS or game not in SPLITS[split]
                or row.get('source_group') != f'soccernet_game_{game}'
                or row.get('official_split') != 'train'):
            raise ValueError(f'Train/validation or evaluation contamination: {row["id"]}')
        image, label = relative_file(row['image']), relative_file(row['label'])
        if (image.parent != (DATA / 'images' / split).resolve()
                or label.parent != (DATA / 'labels' / split).resolve()
                or image.stem != row['id'] or label.stem != row['id']):
            raise ValueError(f'Wrong split path or source ID: {row["id"]}')
        sha = p.digest(image)
        if sha != row['sha256'] or p.digest(label) != row['label_sha256']:
            raise ValueError(f'Image/label SHA256 mismatch: {row["id"]}')
        if row['id'] in ids or sha in hashes:
            raise ValueError(f'Duplicate ID/image bytes across or within splits: {row["id"]}')
        ids.add(row['id'])
        hashes[sha] = split
        width, height = row['width'], row['height']
        decoded = p.cv2.imread(str(image))
        if decoded is None or decoded.shape[:2] != (height, width):
            raise ValueError(f'Image decode/dimensions changed: {row["id"]}')
        boxes = row['bboxes']
        if row['status'] != 'visible' or not boxes:
            raise ValueError('Missing annotation cannot be a detector negative')
        lines = [line.split() for line in label.read_text(encoding='utf-8').splitlines() if line.strip()]
        if len(lines) != len(boxes):
            raise ValueError(f'Not every provider ball is labeled: {row["id"]}')
        for line, box in zip(lines, boxes):
            if len(line) != 5 or line[0] != '0' or len(box) != 4:
                raise ValueError(f'Invalid single-class YOLO ball label: {row["id"]}')
            x, y, X, Y = box
            if not (0 <= x < X <= width and 0 <= y < Y <= height):
                raise ValueError(f'Invalid provider box: {row["id"]}')
            expected = ((x+X)/2/width, (y+Y)/2/height, (X-x)/width, (Y-y)/height)
            values = list(map(float, line[1:]))
            if any(not math.isfinite(v) or abs(v-e) > 5.1e-9 for v, e in zip(values, expected)):
                raise ValueError(f'YOLO label differs from complete provider GT: {row["id"]}')
        paths[split]['images'].add(image)
        paths[split]['labels'].add(label)
        games[split].add(game)
        frames[row['sequence']].append(int(row['source_frame']))
        if int(row['source_frame']) < 1:
            raise ValueError('Provider source frames must be one-based')
        counts[split] += 1
        kinds[split].update(row['gt_kinds'])
    if dict(counts) != EXPECTED_COUNTS or {s: sorted(g) for s, g in games.items()} != SPLITS:
        raise ValueError('Incomplete frozen data or wrong game groups')
    for split in SPLITS:
        for kind, extension in [('images', '*.jpg'), ('labels', '*.txt')]:
            actual = {path.resolve() for path in (DATA / kind / split).glob(extension)}
            if actual != paths[split][kind]:
                raise ValueError(f'Unmanifested/missing {split} {kind}')
    for sequence, source_frames in frames.items():
        ordered = sorted(source_frames)
        if any(b-a < 10 for a, b in zip(ordered, ordered[1:])):
            raise ValueError(f'Insufficient frozen source spacing: {sequence}')
    if p.digest(INITIAL) != INITIAL_SHA:
        raise ValueError('Active007 initialization checkpoint changed')
    saved = p.read_json(INITIAL.parents[2] / 'trained_checkpoint.json')
    if saved['sha256'] != INITIAL_SHA:
        raise ValueError('Active007 checkpoint provenance changed')
    report = dict(manifest_sha256=MANIFEST_SHA, dataset_yaml_sha256=p.digest(yaml_path),
                  images_by_split=dict(counts), games={s: sorted(g) for s, g in games.items()},
                  gt_kinds={s: dict(c) for s, c in kinds.items()}, verified_unique_images=len(hashes),
                  all_positive_labels_match_complete_provider_boxes=True,
                  excluded_evaluation_games=EXCLUDED, minimum_source_frame_distance=10,
                  initial_checkpoint_sha256=INITIAL_SHA)
    return manifest, paths, report


def runtime_info():
    p.choose_device()
    free, total = p.torch.cuda.mem_get_info(0)
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                torch=p.torch.__version__, cuda=p.torch.version.cuda,
                cudnn=p.torch.backends.cudnn.version(), ultralytics=ultralytics.__version__,
                device=p.torch.cuda.get_device_name(0), device_index=0,
                free_gpu_bytes=free, total_gpu_bytes=total)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=8, help='Bounded initial run; resource override only')
    parser.add_argument('--batch', type=int, default=4, help='Resource override; never automatic on OOM')
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch < 1:
        parser.error('epochs and batch must be positive integers')
    if RUN.exists():
        raise FileExistsError(f'Will not overwrite a prior detector019 run: {RUN}')
    manifest, paths, verification = verify_dataset()
    print('Verified frozen detector data:', verification, flush=True)
    runtime = runtime_info()
    RUN.mkdir()  # Exclusive new directory; all older models/data remain intact.
    train_args = dict(data=str(DATA / 'dataset.yaml'), epochs=args.epochs, imgsz=960,
                      batch=args.batch, device=0, workers=0, amp=False, patience=0,
                      plots=False, seed=42, optimizer='AdamW', lr0=0.0001, mosaic=0.0,
                      scale=0.15, project=str(RUN), name='training', verbose=False,
                      save=True, val=True, cache=False, resume=False, exist_ok=False)
    package = Path(ultralytics.__file__).parent
    code_paths = [Path(__file__), Path(p.__file__), p.ROOT / 'experiments/integrated/prepare_context_019.py',
                  package / 'engine/trainer.py', package / 'engine/model.py',
                  package / 'utils/metrics.py', package / 'models/yolo/detect/train.py',
                  package / 'models/yolo/detect/val.py']
    code_hashes = {str(path.resolve()): p.digest(path) for path in code_paths}
    p.write_json(RUN / 'data_verification.json', verification)
    p.write_json(RUN / 'experiment.json', dict(started_utc=datetime.now(timezone.utc).isoformat(),
                 training=train_args, initial_checkpoint=str(INITIAL), initial_sha256=INITIAL_SHA,
                 data_verification=verification, runtime=runtime, code_sha256=code_hashes,
                 selection='Standard Ultralytics game9 validation fitness only; no evaluation-game tuning.',
                 validation_limits='Game9 is reused development validation, not an untouched final test.',
                 oom_policy='Fail on CUDA OOM/backend memory errors; never auto-reduce batch size.',
                 promotion='Experimental checkpoint only; no production defaults changed.'))
    history = []

    def check_loaded_data(trainer):
        for split, loader in [('train', trainer.train_loader), ('val', trainer.test_loader)]:
            actual = {Path(path).resolve() for path in loader.dataset.im_files}
            if actual != paths[split]['images']:
                raise ValueError(f'YOLO loaded a different {split} dataset')
            expected_labels = sum(len(row['bboxes']) for row in manifest['frames'] if row['split'] == split)
            if sum(len(row['cls']) for row in loader.dataset.labels) != expected_labels:
                raise ValueError(f'YOLO dropped/added provider labels in {split}')

    def fixed_epoch(trainer):
        if trainer.args.batch != args.batch or trainer.batch_size != args.batch:
            raise RuntimeError('Trainer changed the frozen batch size')
        # Current Ultralytics otherwise silently halves batch after first-epoch OOM.
        # Epoch-start follows the library's initial reset; a value of 3 forces rethrow.
        trainer._oom_retries = 3

    def record_validation(trainer):
        if 0 <= trainer.epoch < args.epochs:
            row = dict(epoch=trainer.epoch+1, fitness=float(trainer.fitness),
                       metrics={key: float(value) for key, value in trainer.metrics.items()},
                       batch=trainer.batch_size)
            if not math.isfinite(row['fitness']):
                raise RuntimeError('Validation fitness is not finite')
            history.append(row)
            p.write_json(RUN / 'validation_history.json', history)

    started = time.perf_counter()
    try:
        model = p.YOLO(str(INITIAL))
        model.add_callback('on_train_start', check_loaded_data)
        model.add_callback('on_train_epoch_start', fixed_epoch)
        model.add_callback('on_fit_epoch_end', record_validation)
        model.train(**train_args)
        if len(history) != args.epochs:
            raise RuntimeError(f'Expected {args.epochs} validation epochs, found {len(history)}')
        # Exact ties save the later epoch under the installed trainer's standard policy.
        chosen = max(history, key=lambda row: (row['fitness'], row['epoch']))
        checkpoints = {}
        for name in ('best', 'last'):
            path = RUN / f'training/weights/{name}.pt'
            if not path.is_file():
                raise FileNotFoundError(f'Missing trained {name} checkpoint')
            ckpt = p.torch.load(path, map_location='cpu', weights_only=False)
            actual_args = ckpt['train_args']
            for key in ('data', 'epochs', 'batch', 'imgsz', 'amp', 'optimizer', 'lr0', 'seed', 'mosaic', 'scale'):
                if actual_args[key] != train_args[key]:
                    raise RuntimeError(f'{name} checkpoint changed training argument {key}')
            checkpoints[name] = dict(checkpoint=str(path.relative_to(RUN)), sha256=p.digest(path),
                                      bytes=path.stat().st_size, train_metrics=ckpt['train_metrics'])
            if name == 'best' and not math.isclose(float(ckpt['train_metrics']['fitness']), chosen['fitness'], abs_tol=1e-12):
                raise RuntimeError('Saved best checkpoint disagrees with validation-selected fitness')
            del ckpt
        # Detect a dataset or initialization edit during a long training run.
        _, _, after = verify_dataset()
        if after != verification:
            raise RuntimeError('Frozen dataset changed while training')
        if {str(path.resolve()): p.digest(path) for path in code_paths} != code_hashes:
            raise RuntimeError('Training code changed while running')
        p.write_json(RUN / 'trained_checkpoint.json', dict(
            checkpoint=checkpoints['best']['checkpoint'], sha256=checkpoints['best']['sha256'],
            checkpoints=checkpoints, selected_epoch=chosen['epoch'], validation_fitness=chosen['fitness'],
            training_seconds=round(time.perf_counter()-started, 3), completed_utc=datetime.now(timezone.utc).isoformat(),
            experiment_sha256=p.digest(RUN / 'experiment.json'), manifest_sha256=MANIFEST_SHA,
            validation_history_sha256=p.digest(RUN / 'validation_history.json'),
            limits='Game9 development-selected experimental detector; production promotion requires separate regression evaluation.'))
        print('Detector019 training complete:', checkpoints['best'], flush=True)
    except BaseException as error:
        p.write_json(RUN / 'failure.json', dict(type=type(error).__name__, message=str(error),
                     elapsed_seconds=round(time.perf_counter()-started, 3), traceback=traceback.format_exc(),
                     action='No automatic batch/precision/data changes; preserve outputs for inspection.'))
        raise


if __name__ == '__main__':
    main()
