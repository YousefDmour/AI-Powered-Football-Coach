"""Train a scratch 019 context classifier; validation is game9, never gradients.

All imports are CPU-only. CUDA/Torch initialize only inside the explicit train
command, after a completed, hash-bound 019 patch dataset exists.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from experiments.integrated.prepare_patch_019 import (SOURCE, OUTPUT, SOURCE_SHA,
    GAMES, KIND_IDS, digest, read_json, write_json)


def operating_point(scores, labels, nongreen, other, maximum_fp_rate=0., fixed_threshold=None):
    """Select only from validation scores; float32-next threshold handles ties."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    nongreen, other = np.asarray(nongreen, bool), np.asarray(other, bool)
    if scores.shape != labels.shape or not np.isfinite(scores).all() or not ((0 <= scores)&(scores <= 1)).all():
        raise ValueError('Invalid validation scores')
    if labels.ndim != 1 or not set(np.unique(labels)) <= {0,1}:
        raise ValueError('Validation labels must be binary and one-dimensional')
    if nongreen.shape != labels.shape or other.shape != labels.shape:
        raise ValueError('Validation context masks must align with labels')
    if np.any((nongreen|other)&(labels != 1)) or np.any(nongreen&other):
        raise ValueError('Validation context masks must describe disjoint positives')
    if not math.isfinite(maximum_fp_rate) or not 0 <= maximum_fp_rate <= 1:
        raise ValueError('Invalid false-positive budget')
    if fixed_threshold is not None and (not math.isfinite(fixed_threshold) or not .9 <= fixed_threshold <= 1.000001):
        raise ValueError('Invalid fixed validation threshold')
    negative = labels == 0
    positives = labels == 1
    negatives = np.sort(scores[negative])[::-1]
    allowed = int(math.floor(float(maximum_fp_rate)*len(negatives)))
    if fixed_threshold is not None:
        threshold = float(fixed_threshold)
    elif not len(negatives):
        threshold = 1.000001
    elif allowed >= len(negatives):
        threshold = .9
    else:
        above_boundary = float(np.nextafter(np.float32(negatives[allowed]), np.float32(np.inf)))
        threshold = max(.9, above_boundary)
    predicted = scores >= threshold
    result = dict(threshold=threshold, positive_count=int(positives.sum()),
                  negative_count=int(negative.sum()), allowed_false_positives=allowed,
                  true_positive=int((predicted&positives).sum()), false_positive=int((predicted&negative).sum()),
                  nongreen_positive_count=int(nongreen.sum()), nongreen_true_positive=int((predicted&nongreen).sum()),
                  other_positive_count=int(other.sum()), other_true_positive=int((predicted&other).sum()),
                  maximum_fp_rate=float(maximum_fp_rate))
    result['false_positive_rate'] = result['false_positive']/max(result['negative_count'],1)
    result['qualified'] = (len(negatives) >= 100 and result['nongreen_true_positive'] >= 10
                           and result['false_positive'] <= allowed and .9 <= threshold <= 1)
    return result


def inspect_dataset(dataset, manifest_path):
    dataset, manifest_path = Path(dataset), Path(manifest_path)
    summary = read_json(dataset.parent/'summary.json')
    if digest(dataset) != summary['npz_sha256'] or digest(manifest_path) != summary['manifest_sha256']:
        raise ValueError('Patch archive or manifest SHA mismatch')
    manifest = read_json(manifest_path)
    if manifest['source_manifest_sha256'] != SOURCE_SHA or digest(SOURCE/'manifest.json') != SOURCE_SHA:
        raise ValueError('Frozen source manifest changed')
    if manifest['kind_ids'] != KIND_IDS or manifest['split_ids'] != {'train':0,'val':1}:
        raise ValueError('Patch encoding changed')
    with np.load(dataset, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('patches','labels','games','splits','kinds')}
    patches, labels, games, splits, kinds = (arrays[key] for key in ('patches','labels','games','splits','kinds'))
    records = manifest['records']
    n = len(records)
    if patches.dtype != np.uint8 or patches.shape != (n,96,96,3):
        raise ValueError('Unexpected patch pixel shape/type')
    if any(array.shape != (n,) for array in (labels,games,splits,kinds)):
        raise ValueError('Unexpected patch target shape')
    if set(np.unique(labels)) != {0,1} or set(np.unique(splits)) != {0,1}:
        raise ValueError('Both splits and classes required')
    sources = {r['id']:r for r in read_json(SOURCE/'manifest.json')['frames']}
    groups = {}
    for i, r in enumerate(records):
        source = sources[r['source_id']]
        if (int(r['patch_index']) != i or int(r['label']) != int(labels[i]) or int(r['game']) != int(games[i])
                or int(kinds[i]) != KIND_IDS[r['context_type']] or int(splits[i]) != (0 if r['split']=='train' else 1)):
            raise ValueError('Patch manifest/array order or labels differ')
        if r['split'] != source['split'] or int(r['game']) not in GAMES[r['split']] or int(source['game']) != int(games[i]):
            raise ValueError('Patch game split leak')
        if r['source_sha256'] != source['sha256'] or r['source_image'] != source['image']:
            raise ValueError('Patch source provenance changed')
        if (r['label'] == 0) != (r['context_type'] == 'hard_negative'):
            raise ValueError('Patch class/context mismatch')
        if hashlib.sha256(patches[i].tobytes()).hexdigest() != r['patch_sha256']:
            raise ValueError('Patch pixels changed')
        if source['sha256'] in groups and groups[source['sha256']] != r['split']:
            raise ValueError('Source image shared across train/validation')
        groups[source['sha256']] = r['split']
    train_indices = np.flatnonzero(splits == 0)
    val_indices = np.flatnonzero(splits == 1)
    nongreen = (labels == 1)&(kinds == KIND_IDS['non_green_white_positive'])
    other = (labels == 1)&(kinds == KIND_IDS['other_geometry_positive'])
    if set(np.unique(games[train_indices])) != {4,6} or set(np.unique(games[val_indices])) != {9}:
        raise ValueError('Unexpected game assignments')
    if int((labels[val_indices] == 0).sum()) < 100 or min(nongreen[train_indices].sum(),nongreen[val_indices].sum()) < 50:
        raise ValueError('Insufficient validation negatives or non-green GT')
    return arrays, records, train_indices, val_indices, nongreen, other


def rank_point(point):
    return (point['qualified'], point['nongreen_true_positive'], point['other_true_positive'],
            point['true_positive'], -point['threshold'])


def train(dataset, manifest_path, output):
    dataset, manifest_path, output = map(Path, (dataset,manifest_path,output))
    if output.exists():
        raise FileExistsError('Existing patch training run preserved')
    arrays, records, train_indices, val_indices, nongreen, other = inspect_dataset(dataset, manifest_path)
    # Project-local CUDA wheels precede imported model modules only here.
    from experiments.ball import run_ball_pilot as runtime
    from experiments.integrated.patch_model_018 import BallPatchClassifier
    torch = runtime.torch
    runtime.choose_device()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda:0')
    output.mkdir(parents=True)
    plan = dict(seed=42, epochs=30, batch_size=64, train_games=[4,6], validation_games=[9],
                dataset_sha256=digest(dataset), manifest_sha256=digest(manifest_path),
                dataset_path=str(dataset.resolve()),manifest_path=str(manifest_path.resolve()),
                source_manifest_sha256=SOURCE_SHA, detector_sha256=read_json(manifest_path)['detector_sha256'],
                architecture='Scratch BallPatchClassifier96BGR, conv24/48/96/128 + adaptive3x3 + FC64 +1',
                architecture_code_sha256=digest(ROOT_PATH/'experiments/integrated/patch_model_018.py'),
                trainer_sha256=digest(Path(__file__)),
                selection='Primary: maximize white non-green validation true positives under ZERO hard-negative false positives and threshold>=0.9; other-GT then total true positives break ties. At least100val negatives and10non-green true positives to qualify. Validation scores only; no test feedback.',
                additional_points='Also select an optional <=1% validation-negative FP checkpoint with threshold>=0.9, and report fixed0.9 point on both selected checkpoints. Freeze all points before external tests.',
                augmentation='Horizontal reflection; reflect-padded translation <=6patchpixels; brightness gain0.85..1.15 and offset+-0.04; validation unaugmented.',
                crop='Fixed64x64 source context ->96x96 BGR, reflection101 borders, linear resize.',
                optimizer=dict(name='AdamW', learning_rate=.001, weight_decay=.0001,
                               scheduler='CosineAnnealingLR30epochs eta_min1e-5'),
                class_weight='Negative/positive count from training split only', production_enabled=False)
    write_json(output/'plan.json', plan)
    model = BallPatchClassifier().to(device)
    pixels = torch.as_tensor(arrays['patches'], device=device)
    targets = torch.as_tensor(arrays['labels'],device=device,dtype=torch.float32)
    positives = int(arrays['labels'][train_indices].sum())
    negatives = len(train_indices)-positives
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives/max(positives,1),device=device))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=30,eta_min=.00001)
    history, best = [], {}
    started = time.perf_counter()
    for epoch in range(1,31):
        model.train()
        order = np.random.permutation(train_indices)
        losses = []
        for offset in range(0,len(order),64):
            ix = torch.as_tensor(order[offset:offset+64],device=device)
            images = pixels[ix].permute(0,3,1,2).contiguous().float()/255
            flip = torch.rand(len(ix),device=device)<.5
            images[flip] = images[flip].flip(3)
            dy, dx = random.randint(-6,6), random.randint(-6,6)
            images = torch.nn.functional.pad(images,(6,6,6,6),mode='reflect')[:,:,6+dy:102+dy,6+dx:102+dx]
            gain = .85+.3*torch.rand((len(ix),1,1,1),device=device)
            shift = (torch.rand((len(ix),1,1,1),device=device)-.5)*.08
            images = (images*gain+shift).clamp(0,1)*2-1
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images),targets[ix])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        model.eval()
        scores = []
        with torch.inference_mode():
            for offset in range(0,len(val_indices),64):
                ix = torch.as_tensor(val_indices[offset:offset+64],device=device)
                images = pixels[ix].permute(0,3,1,2).contiguous().float()/127.5-1
                scores.extend(model(images).sigmoid().cpu().tolist())
        scores = np.asarray(scores,np.float32)
        args = (scores,arrays['labels'][val_indices],nongreen[val_indices],other[val_indices])
        metrics = dict(epoch=epoch,training_loss=float(np.mean(losses)),
                       strict=operating_point(*args), one_percent=operating_point(*args,maximum_fp_rate=.01),
                       fixed_0_9=operating_point(*args,fixed_threshold=.9))
        for name in ('strict','one_percent'):
            point = metrics[name]
            if name not in best or rank_point(point) > best[name]['rank']:
                best[name] = dict(rank=rank_point(point),point=dict(point),epoch=epoch,
                                  state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                                  scores=scores.copy(), fixed_0_9=dict(metrics['fixed_0_9']))
        history.append(metrics)
        write_json(output/'history.json', history)
        print(metrics,flush=True)
        scheduler.step()
    points = {}
    for name,value in best.items():
        checkpoint = output/('best.pt' if name=='strict' else 'best_one_percent.pt')
        torch.save(dict(state_dict=value['state'],epoch=value['epoch'],threshold=value['point']['threshold'],
                        architecture='BallPatchClassifier96BGR', source_manifest_sha256=SOURCE_SHA,
                        patch_manifest_sha256=plan['manifest_sha256'], operating_point=name),checkpoint)
        score_path = output/f'validation_scores_{name}.npz'
        np.savez_compressed(score_path,scores=value['scores'],labels=arrays['labels'][val_indices],
                            kinds=arrays['kinds'][val_indices],patch_indices=val_indices)
        points[name] = dict(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                            epoch=value['epoch'], selected=value['point'], fixed_0_9=value['fixed_0_9'],
                            validation_scores_sha256=digest(score_path))
    frozen = dict(source_manifest_sha256=SOURCE_SHA, dataset_sha256=plan['dataset_sha256'],
                  patch_manifest_sha256=plan['manifest_sha256'], selection=plan['selection'],
                  points=points, frozen_before_external_tests=True, production_enabled=False)
    write_json(output/'operating_points.json',frozen)
    result = dict(best=points['strict']['selected'], qualified=points['strict']['selected']['qualified'],
                  checkpoint_sha256=points['strict']['checkpoint_sha256'],
                  training_patches=len(train_indices),validation_patches=len(val_indices),
                  training_games=[4,6],validation_games=[9],wall_seconds=time.perf_counter()-started,
                  operating_points_sha256=digest(output/'operating_points.json'),
                  dataset_sha256=plan['dataset_sha256'], source_manifest_sha256=SOURCE_SHA,
                  production_enabled=False)
    write_json(output/'result.json',result)
    print('RESULT',json.dumps(result,indent=2),flush=True)
    return result


def ablation_rank(candidate):
    """Cross-network rank uses the SAME clean validation examples for TP ties."""
    return (candidate['qualified'],candidate['nongreen_true_positive'],
            candidate['common_true_positive'],-candidate['threshold'])


def select_ablation():
    """Freeze main vs white-only choices from game9 validation scores only."""
    destination=OUTPUT/'ablation_selection.json'
    if destination.exists():
        raise FileExistsError('Frozen validation-only ablation selection preserved')
    roots={'main':OUTPUT/'training','white_only':OUTPUT/'white_only/training'}
    prepared={}
    for name,root in roots.items():
        training_plan=read_json(root/'plan.json')
        dataset_path=Path(training_plan['dataset_path']);manifest_path=Path(training_plan['manifest_path'])
        arrays,records,*_=inspect_dataset(dataset_path,manifest_path)
        points=read_json(root/'operating_points.json')
        if points['source_manifest_sha256'] != SOURCE_SHA or not points['frozen_before_external_tests']:
            raise ValueError('Operating points not bound to frozen development-only sources')
        if points['dataset_sha256'] != digest(dataset_path) or points['patch_manifest_sha256'] != digest(manifest_path):
            raise ValueError('Operating points refer to changed patch data')
        prepared[name]=(arrays,records,points)
    main_records=prepared['main'][1]
    main_common={i for i,r in enumerate(main_records) if r['split']=='val' and r['context_type']!='other_geometry_positive'}
    white_common={}
    for row in prepared['white_only'][1]:
        if row['split']!='val':
            continue
        parent=int(row['parent_patch_index'])
        if parent in white_common or parent not in main_common:
            raise ValueError('White-only validation mapping differs from common main data')
        for key in ('source_id','source_sha256','patch_sha256','bbox','label','game','split','context_type'):
            if row[key] != main_records[parent][key]:
                raise ValueError('Ablation changed a common validation example')
        white_common[parent]=row
    if set(white_common)!=main_common:
        raise ValueError('Ablation removed or added common validation examples')
    selected={}
    for variant in ('strict','one_percent'):
        candidates=[]
        for name,root in roots.items():
            arrays,records,operating=prepared[name]
            item=operating['points'][variant]
            checkpoint=root/('best.pt' if variant=='strict' else 'best_one_percent.pt')
            if Path(item['checkpoint']).resolve()!=checkpoint.resolve() or digest(checkpoint)!=item['checkpoint_sha256']:
                raise ValueError('Selected checkpoint path/hash changed')
            score_path=root/f'validation_scores_{variant}.npz'
            if digest(score_path)!=item['validation_scores_sha256']:
                raise ValueError('Validation scores changed')
            with np.load(score_path,allow_pickle=False) as saved:
                scores,labels,kinds,indices=(saved[k] for k in ('scores','labels','kinds','patch_indices'))
            expected=np.flatnonzero(arrays['splits']==1)
            if not np.array_equal(indices,expected) or not np.array_equal(labels,arrays['labels'][indices]) or not np.array_equal(kinds,arrays['kinds'][indices]):
                raise ValueError('Validation score refs/order changed')
            threshold=float(item['selected']['threshold'])
            nongreen=(labels==1)&(kinds==KIND_IDS['non_green_white_positive'])
            other=(labels==1)&(kinds==KIND_IDS['other_geometry_positive'])
            recomputed=operating_point(scores,labels,nongreen,other,
                maximum_fp_rate=0. if variant=='strict' else .01,fixed_threshold=threshold)
            for key in ('qualified','nongreen_true_positive','true_positive','false_positive','negative_count'):
                if recomputed[key]!=item['selected'][key]:
                    raise ValueError('Saved validation operating point does not recompute')
            common=(labels==1)&(kinds!=KIND_IDS['other_geometry_positive'])
            predicted=np.asarray(scores,dtype=np.float64)>=threshold
            candidates.append(dict(name=name,selected_training_root=str(root.resolve()),
                checkpoint=str(checkpoint.resolve()),checkpoint_sha256=item['checkpoint_sha256'],threshold=threshold,
                qualified=bool(recomputed['qualified']),nongreen_true_positive=recomputed['nongreen_true_positive'],
                common_true_positive=int((common&predicted).sum()),raw_true_positive=recomputed['true_positive'],
                common_positive_count=int(common.sum()),false_positive=recomputed['false_positive'],
                negative_count=recomputed['negative_count'],
                operating_points_sha256=digest(root/'operating_points.json')))
        if len({(r['common_positive_count'],r['negative_count']) for r in candidates})!=1:
            raise ValueError('Cross-network validation denominator mismatch')
        winner=max(candidates,key=ablation_rank)
        selected[variant]=dict(winner,candidate_metrics=candidates,
            rank_policy='qualified, white-nongreenTP, commonNG+greenTP, -threshold; exact ties prefer main')
    result=dict(schema='context_patch_ablation_selection_019',source_manifest_sha256=SOURCE_SHA,
        policy='Select main versus white-only using game9 validation only, independently for strict and one-percent FP variants. Common non-green+green TP breaks ties because main includes extra ambiguous OTHER positives.',
        points=selected,common_validation_patch_count=len(main_common),
        main_patch_manifest_sha256=digest(Path(read_json(roots['main']/'plan.json')['manifest_path'])),
        white_only_patch_manifest_sha256=digest(OUTPUT/'white_only/data/manifest.json'),
        selection_code_sha256=digest(Path(__file__)),frozen_before_external_tests=True,production_enabled=False)
    write_json(destination,result)
    print(json.dumps(result,indent=2),flush=True)
    return result


ROOT_PATH = Path(__file__).resolve().parents[2]

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=OUTPUT/'pruned/data/patches.npz')
    parser.add_argument('--manifest',type=Path,default=OUTPUT/'pruned/data/manifest.json')
    parser.add_argument('--output',type=Path,default=OUTPUT/'training')
    parser.add_argument('--inspect-only',action='store_true')
    parser.add_argument('--select-ablation-only',action='store_true')
    args = parser.parse_args()
    if args.select_ablation_only:
        select_ablation()
    elif args.inspect_only:
        values = inspect_dataset(args.dataset,args.manifest)
        print(dict(training_patches=len(values[2]),validation_patches=len(values[3])),flush=True)
    else:
        train(args.dataset,args.manifest,args.output)
