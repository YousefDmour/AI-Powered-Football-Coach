"""Fetch a fixed consecutive window from an excluded official test game."""
import concurrent.futures
import csv
import json
import zipfile
from pathlib import Path
from . import run_ball_pilot as p
from . import soccernet_source as source


def main(sequence="SNMOT-187", count=300, max_download_mb=150):
    if not sequence.startswith('SNMOT-') or not sequence[6:].isdigit() or not 1 <= count <= 750:
        raise ValueError('Invalid sequence or frame count')
    if not isinstance(max_download_mb,int) or isinstance(max_download_mb,bool) or not 1<=max_download_mb<=500:raise ValueError('Download budget must be1..500MB')
    root=p.ROOT/f'outputs/vision/provider_validation_{int(sequence[6:])}'
    if (root/'manifest.json').exists():raise FileExistsError('Existing dataset preserved')
    root.mkdir(exist_ok=True);(root/'images').mkdir(exist_ok=True)
    with zipfile.ZipFile(source.RemoteZip(source.URL_ROOT+'/test.zip',source.SIZES['test'])) as archive:
        index={i.filename:i for i in archive.infolist()}
    prefix=next((n.removesuffix('/gameinfo.ini') for n in index if n.endswith(sequence+'/gameinfo.ini')), None)
    if prefix is None:raise ValueError(f'{sequence} is not available in the official test split')
    game_bytes=source.load_entry('test',index[prefix+'/gameinfo.ini'])
    (root/'gameinfo.ini').write_bytes(game_bytes)
    game=source.parse_ini(game_bytes)
    info=source.parse_ini(source.load_entry('test',index[prefix+'/seqinfo.ini']))
    ball_ids={int(k.removeprefix('trackletid_')) for k,v in game.items() if k.startswith('trackletid_') and v.split(';')[0].strip().lower()=='ball'}
    if not ball_ids:raise ValueError('Sequence has no provider ball identity')
    gt=source.load_entry('test',index[prefix+'/gt/gt.txt'])
    (root/'provider_gt.txt').write_bytes(gt)
    boxes={}
    for line in csv.reader(gt.decode('utf-8-sig').splitlines()):
        n,track=int(line[0]),int(line[1])
        if track in ball_ids:
            x,y,w,h=map(float,line[2:6])
            if w>0 and h>0:boxes.setdefault(n,[]).append([x,y,x+w,y+h])
    entries=sorted((i for n,i in index.items() if n.startswith(prefix+'/img1/') and n.endswith('.jpg')),key=lambda i:i.filename)
    entries=entries[:min(count,len(entries))]
    download_bytes=sum(i.compress_size+1024 for i in entries)
    if download_bytes>max_download_mb*1_000_000:raise ValueError(f'Download needs{download_bytes/1_000_000:.1f}MB; budget is{max_download_mb}MB')
    print(f'Planned bounded download:{download_bytes/1_000_000:.1f}MB',flush=True)
    def fetch(entry):
        n=int(Path(entry.filename).stem);dest=root/'images'/f'{n:06}.jpg'
        if not dest.exists():dest.write_bytes(source.load_entry('test',entry))
        im=p.cv2.imread(str(dest))
        if im is None or im.shape[:2]!=(int(info['imheight']),int(info['imwidth'])):raise ValueError('Invalid image')
        return dict(source_frame=n-1,provider_frame=n,image=str(dest.relative_to(root)),sha256=p.digest(dest),
                    visibility='visible' if len(boxes.get(n,[]))==1 else 'uncertain',bbox=boxes[n][0] if len(boxes.get(n,[]))==1 else None)
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for i,row in enumerate(pool.map(fetch,entries),1):
            rows.append(row)
            if i%25==0:print('downloaded',i,flush=True)
    writer=p.cv2.VideoWriter(str(root/'source.mp4'),p.cv2.VideoWriter_fourcc(*'mp4v'),float(info['framerate']),(int(info['imwidth']),int(info['imheight'])))
    if not writer.isOpened():raise OSError('Video writer unavailable')
    for row in rows:writer.write(p.cv2.imread(str(root/row['image'])))
    writer.release()
    p.write_json(root/'manifest.json',dict(dataset=source.DATASET,revision=source.REVISION,official_split='test',sequence=game['name'],game_id=game['gameid'],fps=float(info['framerate']),frames=rows,source_sha256=p.digest(root/'source.mp4'),provider_gt_sha256=p.digest(root/'provider_gt.txt'),gameinfo_sha256=p.digest(root/'gameinfo.ini'),download_bytes_planned=download_bytes,max_download_mb=max_download_mb,policy=f'Fixed first {count} consecutive frames. Missing labels are uncertain. Group overlap must be audited before evaluation.'))
    p.write_json(root/'labels.json',dict(source_sha256=p.digest(root/'source.mp4'),frames=[dict(source_frame=r['source_frame'],visibility=r['visibility'],center=[(r['bbox'][0]+r['bbox'][2])/2,(r['bbox'][1]+r['bbox'][3])/2] if r['bbox'] else None) for r in rows]))
    print('ready',len(rows),game['name'],game['gameid'],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--sequence',default='SNMOT-187');parser.add_argument('--frames',type=int,default=300);parser.add_argument('--max-download-mb',type=int,default=150)
    args=parser.parse_args();main(args.sequence,args.frames,args.max_download_mb)
