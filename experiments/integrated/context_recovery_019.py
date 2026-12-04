"""Score and replay frozen019 context candidates; no annotations enter inference."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.ball import run_ball_pilot as p
from vision.ball_patch_recovery import BallPatchClassifier,tensor_patches,crop_patch,ScoredBallRecovery
from vision.ball_quality import horizontal_box_visible
from vision.ball_tracking import valid_ball

POLICY=dict(minimum_raw_confidence=.1,minimum_stronger_confidence=.2,pair_iou=.4,
    maximum_pair_center_distance=8,confirmation_frames=3,maximum_source_step=85,
    appearance_ambiguity_margin=.05,pairing='same019checkpoint at960+1280, correlated evidence',
    candidate_filter='geometry3..36,aspect.4..2.5,horizontal edge, failsvalid_ball; no white requirement')


def context_candidate(image,box):
    if not horizontal_box_visible(image.shape[1],box):return False
    try:x1,y1,x2,y2=map(float,box)
    except (TypeError,ValueError):return False
    width,height=x2-x1,y2-y1
    return (all(math.isfinite(v) for v in (x1,y1,x2,y2)) and 3<=width<=36 and
            3<=height<=36 and .4<=width/height<=2.5 and not valid_ball(image,box))


def score(raw,checkpoint,output):
    raw,checkpoint,output=map(Path,(raw,checkpoint,output))
    if output.exists():raise FileExistsError('Preserve previous scores')
    cache=p.read_json(raw);source=Path(cache['source']);baseline=Path(cache['baseline_tracks'])
    if p.digest(source)!=cache['source_sha256'] or p.digest(baseline)!=cache['baseline_tracks_sha256']:raise ValueError('Changed detector inputs')
    # Bind model/threshold to the pre-test game9 operating-point record.
    points=p.read_json(checkpoint.parent/'operating_points.json')
    selected=[(name,row) for name,row in points['points'].items() if row['checkpoint_sha256']==p.digest(checkpoint)]
    if len(selected)!=1:raise ValueError('Classifier not in frozen operating points')
    variant,point=selected[0]
    if not point['selected']['qualified']:raise ValueError('Classifier failed game9 component gate')
    plan=p.read_json(checkpoint.parent/'plan.json')
    if plan['detector_sha256']!=cache['model_sha256']:raise ValueError('Classifier mined from a different detector')
    state=p.torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['threshold']!=point['selected']['threshold']:raise ValueError('Selected threshold mismatch')
    if state.get('architecture')!='BallPatchClassifier96BGR':raise ValueError('Unexpected network')
    device=p.torch.device('cuda:0' if p.torch.cuda.is_available() else 'cpu')
    model=BallPatchClassifier().to(device);model.load_state_dict(state['state_dict']);model.eval()
    by_frame={r['source_frame']:r for r in cache['records']};records=[];patches_scored=0
    cap=p.cv2.VideoCapture(str(source));cap.set(p.cv2.CAP_PROP_POS_FRAMES,cache['source_start_frame'])
    try:
        for n in range(cache['source_start_frame'],cache['source_start_frame']+cache['processed_frames']):
            ok,image=cap.read()
            if not ok:raise ValueError('Source ended during scoring')
            record=by_frame.get(n,dict(source_frame=n,first=[],second=[]));row=dict(source_frame=n)
            for key in ('first','second'):
                row[key]=[dict(c) for c in record[key] if context_candidate(image,c['bbox']) and c['confidence']>=.1]
            candidates=row['first']+row['second']
            if candidates:
                pixels=np.stack([crop_patch(image,c['bbox']) for c in candidates])
                with p.torch.inference_mode():values=model(tensor_patches(pixels,device)).sigmoid().cpu().tolist()
                for c,value in zip(candidates,values):c['appearance_score']=float(value)
                patches_scored+=len(candidates)
            row['cut']=n in cache['scene_cuts'];records.append(row)
    finally:cap.release()
    result=dict(cache,records=records,raw_cache_sha256=p.digest(raw),patch_checkpoint=str(checkpoint.resolve()),
        patch_checkpoint_sha256=p.digest(checkpoint),operating_point=variant,selected_threshold=point['selected']['threshold'],operating_points_sha256=p.digest(checkpoint.parent/'operating_points.json'),patches_scored=patches_scored,policy=POLICY,
        scoring_code_sha256=p.digest(Path(__file__)),limits='No GT read. Sigmoid is not a calibrated probability.')
    output.parent.mkdir(parents=True,exist_ok=True)
    p.write_json(output,result);return result


def apply(scored,threshold,output):
    scored,output=map(Path,(scored,output))
    if output.exists():raise FileExistsError('Preserve previous trial')
    if not math.isfinite(threshold) or not .9<=threshold<=1.000001:raise ValueError('Frozen val9 threshold required')
    cache=p.read_json(scored);baseline=Path(cache['baseline_tracks'])
    if p.digest(baseline)!=cache['baseline_tracks_sha256']:raise ValueError('Baseline changed')
    if p.digest(Path(cache['source']))!=cache['source_sha256']:raise ValueError('Source changed')
    if p.digest(Path(cache['patch_checkpoint']))!=cache['patch_checkpoint_sha256']:raise ValueError('Patch checkpoint changed')
    if threshold!=cache['selected_threshold']:raise ValueError('Only the frozen game9 threshold is allowed')
    if cache['policy']!=POLICY:raise ValueError('Recovery policy changed after scoring')
    before=pd.read_csv(baseline);records=cache['records']
    if before.source_frame.tolist()!=[r['source_frame'] for r in records]:raise ValueError('Frame timeline mismatch')
    tracker=ScoredBallRecovery(min(threshold,1.));rows=[];diagnostics=[]
    for old,record in zip(before.to_dict('records'),records):
        recovered=tracker.update(record['source_frame'],record['first'],record['second'],cut=record['cut'])
        new=dict(old);added=old['state']!='observed' and recovered['state']=='observed' and threshold<=1.
        if added:new.update(state='observed',x=recovered['x'],y=recovered['y'],confidence=recovered['confidence'],origin='scored_ball_recovery_019',model_disagreement=False)
        rows.append(new);diagnostic=dict(tracker.last,input_scope=POLICY['candidate_filter'])
        diagnostics.append(dict(source_frame=record['source_frame'],added=added,**diagnostic))
    after=pd.DataFrame(rows);selected=before.state.eq('observed')
    pd.testing.assert_frame_equal(before.loc[selected].reset_index(drop=True),after.loc[selected,before.columns].reset_index(drop=True),check_dtype=False,check_exact=True)
    # Preserve original observed field strings, including full CSV precision.
    with baseline.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);header=list(reader.fieldnames);literal=list(reader)
    for original,new,diagnostic in zip(literal,rows,diagnostics):
        if diagnostic['added']:
            original.update(state='observed',x=repr(new['x']),y=repr(new['y']),confidence=repr(new['confidence']),origin=new['origin'])
            if 'model_disagreement' in header:original['model_disagreement']='False'
            if 'candidate_count' in header:original['candidate_count']=str(max(2,int(original['candidate_count'])))
    output.mkdir(parents=True)
    with (output/'ball_tracks.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=header);writer.writeheader();writer.writerows(literal)
    with baseline.open(encoding='utf-8-sig',newline='') as stream:original_rows=list(csv.DictReader(stream))
    with (output/'ball_tracks.csv').open(encoding='utf-8-sig',newline='') as stream:written_rows=list(csv.DictReader(stream))
    if any(old['state']=='observed' and old!=new for old,new in zip(original_rows,written_rows)):
        raise AssertionError('Existing observed CSV fields changed')
    summary=p.read_json(baseline.parent/'summary.json');summary.update(patch_recovery=dict(schema='experimental019',checkpoint=cache['patch_checkpoint'],checkpoint_sha256=cache['patch_checkpoint_sha256'],threshold=threshold,policy=POLICY),patch_added_frames=sum(d['added'] for d in diagnostics),state_counts=after.state.value_counts().to_dict(),parent_tracks_sha256=p.digest(baseline),scored_cache_sha256=p.digest(scored),production_enabled=False)
    summary['detector_runtime_metadata']={key:summary.pop(key) for key in ('wall_seconds','processing_fps') if key in summary}
    summary['timing']=dict(status='cached_comparison_no_integrated_runtime',inference_performed=False)
    p.write_json(output/'summary.json',summary);p.write_json(output/'diagnostics.json',diagnostics)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    s=sub.add_parser('score');s.add_argument('--raw',type=Path,required=True);s.add_argument('--checkpoint',type=Path,required=True);s.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('apply');a.add_argument('--scored',type=Path,required=True);a.add_argument('--threshold',type=float,required=True);a.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();kwargs=vars(args).copy();action=kwargs.pop('action')
    result=score(**kwargs) if action=='score' else apply(**kwargs)
    print({key:result[key] for key in ('patches_scored','patch_added_frames','production_enabled') if key in result},flush=True)

if __name__=='__main__':main()
