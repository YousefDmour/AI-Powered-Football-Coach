"""Run a frozen checkpoint on source-verified provider labels from SNMOT-187."""
import csv
import json
from pathlib import Path
from . import run_ball_pilot as p
from vision.team_tracking import run as people
from vision.track_ball import run as ball
from vision.evaluate_ball import evaluate
import pandas as pd


def main():
    root=p.ROOT/'outputs/vision/provider_validation_187'
    manifest=p.read_json(root/'manifest.json');labels=p.read_json(root/'labels.json')
    if p.digest(root/'source.mp4')!=manifest['source_sha256']:raise ValueError('Video changed')
    if p.digest(root/'provider_gt.txt')!=manifest['provider_gt_sha256']:raise ValueError('Provider annotations changed')
    dev=p.WORK/'pilot_006_reviewed/development';seen={}
    for split in ('train','val'):
        for path in (dev/'images'/split).glob('*'):
            if path.is_file():seen[p.digest(path)]=str(path)
    for row in manifest['frames']:
        if p.digest(root/row['image'])!=row['sha256']:raise ValueError('Image changed')
        if row['sha256'] in seen:raise ValueError('Training/evaluation image overlap')
    count=len(manifest['frames']);checkpoint=p.WORK/'pilot_007_medium/training/weights/best.pt'
    expected=p.read_json(p.WORK/'pilot_007_medium/trained_checkpoint.json')['sha256']
    if p.digest(checkpoint)!=expected:raise ValueError('Checkpoint changed')
    output=root/'current'
    if output.exists():raise FileExistsError(output)
    _,player_meta=people(video=root/'source.mp4',output=output/'players',max_frames=count)
    table,meta=ball(video=root/'source.mp4',output=output/'ball',model=checkpoint,max_frames=count,
                    players_csv=output/'players/tracks.csv',search='association_verified',ball_class=0,imgsz=960,recover_closeups=True)
    result=evaluate(table,labels['frames'])
    result.update(source_sha256=manifest['source_sha256'],model_sha256=expected,
                  provider_gt_sha256=manifest['provider_gt_sha256'],training_validation_images_hash_checked=len(seen),
                  sequence=manifest['sequence'],game_id=manifest['game_id'],
                  limits='Provider-labeled consecutive window from an excluded official test game. Same sequence was previously sampled sparsely; expanded evaluation is not a new untouched test set. Missing provider labels are uncertain, not absence. Team colors and possession not evaluated on this external kit. No threshold or weight updates on these frames.')
    p.write_json(root/'evaluation.json',result)
    print({k:v for k,v in result.items() if k!='details'},flush=True)
    # Side by side provider center (cyan) and measured prediction (orange).
    import cv2
    cap=cv2.VideoCapture(str(root/'source.mp4'));writer=None
    try:
        w,h=int(cap.get(3)),int(cap.get(4));writer=cv2.VideoWriter(str(root/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),manifest['fps'],(w,h))
        if not writer.isOpened():raise OSError('Cannot create comparison video')
        for truth,row in zip(labels['frames'],table.to_dict('records')):
            ok,image=cap.read()
            if not ok:raise ValueError('Incomplete source video')
            if truth['center']:
                cv2.circle(image,tuple(round(v) for v in truth['center']),15,(255,255,0),2)
            if row['state']=='observed':cv2.circle(image,(round(row['x']),round(row['y'])),9,(0,160,255),2)
            cv2.putText(image,'CYAN: provider | ORANGE: model | frame '+str(row['source_frame']),(15,35),0,.7,(255,255,255),2)
            writer.write(image)
    finally:
        cap.release()
        if writer:writer.release()


if __name__=='__main__':main()
