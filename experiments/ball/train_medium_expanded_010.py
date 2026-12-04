"""Fine-tune the current medium model on a fixed disjoint expansion subset."""
from . import run_ball_pilot as p
import shutil
import yaml


def main():
    run=p.WORK/'pilot_010_medium_expanded'
    if run.exists():raise FileExistsError(run)
    source=p.WORK/'pilot_008_expanded/development';base=p.WORK/'pilot_006_reviewed/development'
    expansion=p.read_json(p.WORK/'pilot_008_expanded/expansion.json')
    frames=[r for r in expansion['frames'] if r['source_group'] in ('soccernet_game_4','soccernet_game_6')]
    frames=sorted(frames,key=lambda r:r['id']);selected=[frames[int(i*len(frames)/400)] for i in range(min(400,len(frames)))]
    manifest=[];test=p.read_json(p.ROOT/'outputs/vision/provider_validation_187/manifest.json');test_hashes={r['sha256'] for r in test['frames']}
    for split in ('train','val'):
        for kind in ('images','labels'):(run/'development'/kind/split).mkdir(parents=True)
        paths=sorted((base/'images'/split).glob('*.jpg'))
        if split=='train':paths += [source/r['image'] for r in selected]
        seen=set()
        for image in paths:
            sha=p.digest(image)
            if sha in test_hashes:raise ValueError('Test image contamination')
            if sha in seen:continue
            seen.add(sha)
            label=(base/'labels'/split/(image.stem+'.txt')) if image.parent==(base/'images'/split) else source/'labels/train'/(image.stem+'.txt')
            if not label.is_file():raise ValueError('Missing provider label')
            for item,kind in ((image,'images'),(label,'labels')):shutil.copy2(item,run/'development'/kind/split/item.name)
            manifest.append(dict(split=split,image=image.name,image_sha256=sha,label_sha256=p.digest(label)))
    data=run/'development/data.yaml';data.write_text(yaml.safe_dump(dict(path=str((run/'development').resolve()),train='images/train',val='images/val',names={0:'ball'})))
    p.write_json(run/'split.json',dict(frames=manifest,expansion_games=['4','6'],test_game_excluded='11',policy='Fixed 400-image provider expansion plus existing reviewed data. No test labels used. Three epochs fixed before training. Checkpoint selected by existing validation loss/metrics.'))
    model=p.WORK/'pilot_007_medium/training/weights/best.pt'
    p.write_json(run/'experiment.json',dict(initial_model_sha256=p.digest(model),epochs=3,seed=42))
    print('training split',sum(r['split']=='train' for r in manifest),'validation',sum(r['split']=='val' for r in manifest),flush=True)
    detector=p.YOLO(str(model))
    detector.train(data=str(data),epochs=3,imgsz=960,batch=4,device=0,workers=0,amp=False,patience=0,plots=False,seed=42,optimizer='AdamW',lr0=.0001,mosaic=0,scale=.15,project=str(run),name='training',verbose=False)
    best=run/'training/weights/best.pt';p.write_json(run/'trained_checkpoint.json',dict(checkpoint='training/weights/best.pt',sha256=p.digest(best),limits='Experimental three-epoch medium-model expansion; not promoted until regression evaluation.'))


if __name__=='__main__':main()
