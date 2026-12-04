"""Compare causal heatmaps at two resolutions on a fixed unused sequence."""
import csv, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import run_temporal_fallback_002 as reference
from .soccernet_source import catalog, load_entry, parse_ini

t, p = reference.temporal, reference.pilot
out = p.WORK / 'temporal_resolution_003'
sequence = 'SNMOT-194'


def main():
    p.choose_device()
    out.mkdir(exist_ok=True)
    entries, rows = catalog('test')
    source = next(row for row in rows if row['name'] == sequence)
    prefix = source['prefix']
    info = parse_ini(load_entry('test', entries[prefix + '/seqinfo.ini']))
    width, height = int(info['imWidth']), int(info['imHeight'])
    assert int(info['frameRate']) == 25
    labels = {}
    gt = load_entry('test', entries[prefix + '/gt/gt.txt']).decode('utf-8-sig')
    for n, track, x, y, w, h, *_ in csv.reader(gt.splitlines()):
        if int(track) in source['ball_ids']:
            x, y, w, h = map(float, (x, y, w, h))
            labels.setdefault(int(n), []).append([x, y, x+w, y+h])
    # Pick the first fixed 60-frame window with enough unambiguous labels.
    start = next(n for n in range(1, int(info['seqLength'])-59, 60)
                 if sum(len(labels.get(i, ())) == 1 for i in range(n,n+60)) >= 30)
    def fetch(n):
        name = f'{n:06}.jpg'
        path = out / name
        path.write_bytes(load_entry('test', entries[f'{prefix}/img1/{name}']))
        boxes = labels.get(n, [])
        return dict(image=name, source_frame=n, sha256=p.digest(path),
                    visibility='visible' if len(boxes)==1 else 'uncertain',
                    bbox=boxes[0] if len(boxes)==1 else None, width=width,height=height)
    with ThreadPoolExecutor(10) as pool:
        frames = list(pool.map(fetch,range(start,start+60)))
    clip = dict(sequence=sequence,game=source['game'],width=width,height=height,fps=25,frames=frames)
    p.write_json(out/'source_manifest.json',clip)
    hashes = {row['sha256'] for row in frames}
    for root,name in ((t.ROOT/'data','manifest.json'),(reference.expansion.DATA,'reviewed_manifest.json')):
        assert all(str(c['game']) != source['game'] for c in p.read_json(root/name)['clips'])
    result = {}
    for size in (640, 960):
        t.WIDTH,t.HEIGHT=size,size*9//16
        base=t.load_training(hashes)
        more=t.load_training(hashes,reference.expansion.DATA,'reviewed_manifest.json')
        assert not more['val']
        net=t.train(base['train']+more['train'],3)
        weight=out/f'temporal_{size}.pt'
        t.torch.save(net.state_dict(),weight)
        threshold,validation=t.validation_threshold(net,base['val'],3)
        result[str(size)]=dict(model_sha256=p.digest(weight),threshold=threshold,validation=validation,
                               score=t.score_clip(net,3,threshold,out,clip))
        p.write_json(out/'report.json',dict(sequence=sequence,game=source['game'],start=start,
                     label_policy='Provider boxes; missing or ambiguous labels excluded, no verified negatives.',
                     limits='Sequence unused in existing manifests; game 11 previously used in other project evaluations.',results=result))


if __name__ == '__main__':
    main()
