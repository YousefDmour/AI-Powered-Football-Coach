"""Train scratch patch discrimination ongame4, select operating point ongame6."""
from pathlib import Path
import argparse,json,time,random,hashlib
import numpy as np
from experiments.ball import run_ball_pilot as p
from experiments.integrated.patch_model_018 import BallPatchClassifier


def summarize(scores,labels,nongreen):
    negatives=scores[labels==0]
    threshold=max(.9,float(negatives.max())+1e-6) if len(negatives) else 1.000001
    predicted=scores>=threshold;positive=labels==1;negative=~positive
    result=dict(threshold=threshold,positive_count=int(positive.sum()),negative_count=int(negative.sum()),nongreen_positive_count=int(nongreen.sum()),true_positive=int((predicted&positive).sum()),false_positive=int((predicted&negative).sum()),nongreen_true_positive=int((predicted&nongreen).sum()))
    result['qualified']=len(negatives)>=100 and result['nongreen_true_positive']>=10 and result['false_positive']==0 and threshold<=1
    return result


def train(dataset,manifest,output):
    dataset,manifest,output=map(Path,(dataset,manifest,output))
    if output.exists():raise FileExistsError('Existing training run preserved')
    source=p.read_json(manifest);records=source['records'] if isinstance(source,dict) else source
    arrays=np.load(dataset);patches,labels,games=arrays['patches'],arrays['labels'],arrays['games']
    if any(int(r['label'])!=int(labels[i]) or int(r['game'])!=int(games[i]) or int(r.get('patch_index',i))!=i for i,r in enumerate(records)):raise ValueError('Patch manifest labels or group order differ')
    if len(patches)!=len(records) or patches.shape[1:]!=(96,96,3) or patches.dtype!=np.uint8:raise ValueError('Unexpected patch dataset')
    if set(np.unique(games))!={4,6} or not set(np.unique(labels))<={0,1}:raise ValueError('Unexpected training groups or labels')
    train_indices=np.flatnonzero(games==4);val_indices=np.flatnonzero(games==6)
    nongreen=np.array([int(labels[i])==1 and 'nongreen' in str(r.get('context_type',r.get('kind',''))).replace('_','').replace('-','').lower() for i,r in enumerate(records)])
    if nongreen[train_indices].sum()<50 or nongreen[val_indices].sum()<50:raise ValueError('Insufficient eligible non-green positives')
    output.mkdir(parents=True);random.seed(42);np.random.seed(42);torch=p.torch;torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    if not torch.cuda.is_available():raise RuntimeError('Project-local CUDA runtime required')
    device=torch.device('cuda:0');model=BallPatchClassifier().to(device);pixels=torch.as_tensor(patches,device=device);targets=torch.as_tensor(labels,device=device,dtype=torch.float32)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=30,eta_min=.00001)
    positives=int(labels[train_indices].sum());negatives=len(train_indices)-positives
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives/max(positives,1),device=device))
    history=[];best=None;best_state=None;started=time.perf_counter();batch_size=64
    plan=dict(seed=42,epochs=30,batch_size=batch_size,train_game=4,validation_game=6,dataset_sha256=p.digest(dataset),manifest_sha256=p.digest(manifest),model_code_sha256=p.digest(p.ROOT/'experiments/integrated/patch_model_018.py'),selection='Maximum non-green validation true positives under zero false positives, threshold>=0.9. At least100validationnegatives and10true nongreen positives required; no191/192images or labels used.',augmentation='Horizontal reflection, shift<=6patchpixels, brightnessgain0.85..1.15, additiveoffset<=.04; labels unchanged.',runtime_proposal_gates=dict(minimum_raw_confidence=.1,minimum_stronger_confidence=.2,pair_iou=.4,pair_center_distance=8,confirmation_frames=3,max_step=85,ambiguity_margin=.05),notes='Scratch classifier, no pretrained classification weights. Score is not a calibrated probability. Provider game6is model-selection data, not an independent final test.')
    p.write_json(output/'plan.json',plan)
    for epoch in range(30):
        model.train();order=np.random.permutation(train_indices);losses=[]
        for offset in range(0,len(order),batch_size):
            indices=torch.as_tensor(order[offset:offset+batch_size],device=device)
            images=pixels[indices].permute(0,3,1,2).contiguous().float()/255
            flip=torch.rand(len(indices),device=device)<.5;images[flip]=images[flip].flip(3)
            images=torch.roll(images,shifts=(random.randint(-6,6),random.randint(-6,6)),dims=(2,3))
            gain=.85+.3*torch.rand((len(indices),1,1,1),device=device);shift=(torch.rand((len(indices),1,1,1),device=device)-.5)*.08
            images=(images*gain+shift).clamp(0,1)*2-1
            optimizer.zero_grad(set_to_none=True);loss=loss_fn(model(images),targets[indices]);loss.backward();optimizer.step();losses.append(float(loss.item()))
        model.eval();scores=[]
        with torch.inference_mode():
            for offset in range(0,len(val_indices),batch_size):
                ix=torch.as_tensor(val_indices[offset:offset+batch_size],device=device);images=pixels[ix].permute(0,3,1,2).contiguous().float()/127.5-1;scores.extend(model(images).sigmoid().cpu().tolist())
        scores=np.asarray(scores);metrics=summarize(scores,labels[val_indices],nongreen[val_indices]);metrics.update(epoch=epoch+1,training_loss=float(np.mean(losses)))
        history.append(metrics);rank=(metrics['nongreen_true_positive'],-metrics['threshold'])
        if best is None or rank>best[0]:best=(rank,dict(metrics));best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(metrics,flush=True);p.write_json(output/'history.json',history);scheduler.step()
    checkpoint=output/'best.pt';torch.save(dict(state_dict=best_state,epoch=best[1]['epoch'],threshold=best[1]['threshold'],architecture='BallPatchClassifier96BGR'),checkpoint)
    result=dict(best=best[1],qualified=best[1]['qualified'],checkpoint_sha256=p.digest(checkpoint),dataset_sha256=plan['dataset_sha256'],wall_seconds=time.perf_counter()-started,training_patches=len(train_indices),validation_patches=len(val_indices),validation_game=6,selection_policy=plan['selection'],production_enabled=False)
    p.write_json(output/'result.json',result);print('training result',result,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dataset',type=Path,required=True);parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();train(args.dataset,args.manifest,args.output)

if __name__=='__main__':main()
