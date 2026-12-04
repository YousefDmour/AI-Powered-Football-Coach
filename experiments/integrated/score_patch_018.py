"""Score current non-green candidate patches with the frozen game4/game6 classifier."""
from pathlib import Path
import argparse
import numpy as np
from experiments.ball import run_ball_pilot as p
from experiments.integrated.patch_model_018 import BallPatchClassifier,tensor_patches
from experiments.integrated.prepare_patch_018 import crop_patch


def score(cache_file,training,output):
    cache_file,training,output=map(Path,(cache_file,training,output))
    if output.exists():raise FileExistsError('Scored measurements preserved')
    result=p.read_json(training/'result.json')
    if not result['qualified']:raise ValueError('Classifier failed validation gate')
    checkpoint=training/'best.pt'
    if p.digest(checkpoint)!=result['checkpoint_sha256']:raise ValueError('Classifier checkpoint changed')
    cache=p.read_json(cache_file);source=Path(cache['source'])
    if p.digest(source)!=cache['source_sha256']:raise ValueError('Source changed')
    device=p.torch.device('cuda:0' if p.torch.cuda.is_available() else 'cpu')
    model=BallPatchClassifier().to(device);state=p.torch.load(checkpoint,map_location=device,weights_only=True);model.load_state_dict(state['state_dict']);model.eval()
    if state['threshold']!=result['best']['threshold']:raise ValueError('Selected threshold mismatch')
    cap=p.cv2.VideoCapture(str(source));cap.set(p.cv2.CAP_PROP_POS_FRAMES,cache['source_start_frame']);rows=[];p.cv2.setNumThreads(2);patch_count=0
    try:
        for record in cache['records']:
            ok,image=cap.read()
            if not ok:raise ValueError('Source ended while scoring')
            row=dict(record);row['first']=[dict(c) for c in record['first']];row['second']=[dict(c) for c in record['second']];candidates=row['first']+row['second'];selected=[c for c in candidates if c['confidence']>=.1]
            for candidate in candidates:candidate['appearance_score']=0.
            if selected:
                images=np.stack([crop_patch(image,c['bbox']) for c in selected])
                with p.torch.inference_mode():scores=model(tensor_patches(images,device)).sigmoid().cpu().tolist()
                for candidate,value in zip(selected,scores):candidate['appearance_score']=float(value)
                patch_count+=len(selected)
            rows.append(row)
    finally:cap.release()
    out=dict(cache,records=rows,raw_cache_sha256=p.digest(cache_file),patch_checkpoint=str(checkpoint.resolve()),patch_checkpoint_sha256=result['checkpoint_sha256'],appearance_threshold=state['threshold'],patches_scored=patch_count,score_limits='Scratch classifier sigmoid score is not a calibrated probability; game6validation selected this fixed threshold. Current pixels only; no reference labels read.')
    output.parent.mkdir(parents=True,exist_ok=True);p.write_json(output,out);print('scored',patch_count,'patches',output,flush=True)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cache',type=Path,required=True);parser.add_argument('--training',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();score(args.cache,args.training,args.output)

if __name__=='__main__':main()
