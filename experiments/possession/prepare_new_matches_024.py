"""Prepare source-only, match-disjoint phase024 clips from official GSR validation.

Only sequences_info.json and original JPG ZIP members may be downloaded.
No Labels-GameState.json, GT coordinates, model or classifier are loaded.
"""
from __future__ import annotations
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
import zipfile

import cv2
import numpy as np
from experiments.ball import soccernet_source as source
from project_paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / 'outputs/vision/match_validation_024/sources'
DATASET = 'SoccerNet/SN-GSR-2024'
REVISION = '3cc710eb6d53a23350a3d2863311c1c0a2e645d7'
ARCHIVE_BYTES = 11169497921
URL = f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/valid.zip'
SELECTED = (
    dict(sequence='SNGS-021', match_group='soccernet_sequences021_039', inferred_game_id='2',
         team_labels={'team_a':'blue shirts', 'team_b':'white shirts'},
         fingerprint='Nighttime Swissporarena/Luzern: blue-white seating, Swisspor/Creatanet boards, blue vs plain white shirts.'),
    dict(sequence='SNGS-078', match_group='soccernet_sequences078_096', inferred_game_id='5',
         team_labels={'team_a':'blue shirts', 'team_b':'white shirts with green horizontal hoops'},
         fingerprint='Daylight St Gallen setting: FCSG mark, green-white seating, blue vs white-green hooped shirts.'),
)
DOCS = [
 'https://www.soccer-net.org/tasks/tracking',
 'https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Cioppa_SoccerNet-Tracking_Multiple_Object_Tracking_Dataset_and_Benchmark_in_Soccer_Videos_CVPRW_2022_paper.pdf',
 'https://www.soccer-net.org/tasks/game-state-reconstruction',
 f'https://huggingface.co/datasets/{DATASET}/tree/{REVISION}',
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def audit_prior():
    """Audit numeric metadata AND identifier-only source manifests before selection."""
    files=[]; by_game={}; by_sequence={}; groups=set(); skipped=[]
    def examine(value, games):
        if isinstance(value, dict):
            for k,v in value.items():
                if k.lower() in ('game','game_id','gameid','provider_game_id') and isinstance(v,(str,int)) and str(v).isdigit():games.add(str(v))
                if k=='source_group' and isinstance(v,str):
                    groups.add(v)
                    m=re.fullmatch(r'soccernet_game_(\d+)',v)
                    if m:games.add(m[1])
                if isinstance(v,(dict,list)):examine(v,games)
        elif isinstance(value,list):
            for item in value:
                if isinstance(item,(dict,list)):examine(item,games)
    for base in ('outputs','data'):
        for path in sorted((PROJECT_ROOT/base).rglob('*.json')):
            if ROOT.parent in path.parents:continue
            if path.stat().st_size>30_000_000:
                skipped.append(str(path.relative_to(PROJECT_ROOT)));continue
            # All JSON metadata is audited; only identity fields are retained.
            try:
                text=path.read_text(encoding='utf-8-sig');obj=json.loads(text)
            except (OSError,ValueError,UnicodeError):continue
            seqs=sorted(set(re.findall(r'(?:SNMOT|SNGS)-\d{3}',text)))
            games=set();examine(obj,games)
            if not seqs and not games:continue
            rel=str(path.relative_to(PROJECT_ROOT));files.append(dict(path=rel,sha256=sha(path),game_ids=sorted(games,key=int),sequences=seqs))
            for game in games:by_game.setdefault(game,[]).append(rel)
            for seq in seqs:by_sequence.setdefault(seq,[]).append(rel)
    # Metadata INIs identify source games even if a JSON manifest is absent.
    ini_files=[]
    for path in (PROJECT_ROOT/'outputs').rglob('gameinfo.ini'):
        if ROOT.parent in path.parents:continue
        match=re.search(r'gameID\s*=\s*(\d+)',path.read_text(encoding='utf-8-sig'),re.I)
        if match:
            rel=str(path.relative_to(PROJECT_ROOT));by_game.setdefault(match[1],[]).append(rel)
            ini_files.append(dict(path=rel,sha256=sha(path),game_id=match[1]))
    old_numbers=sorted({int(s[-3:]) for s in by_sequence})
    for lo,hi in ((21,39),(78,96)):
        overlap=[n for n in old_numbers if lo<=n<=hi]
        if overlap:raise ValueError(f'Previously used selected game group {lo}..{hi}: {overlap}')
    if any(g in by_game for g in ('2','5')):raise ValueError('Selected inferred match has numeric prior exposure')
    return dict(schema='source_exposure_audit024',created_utc=datetime.now(timezone.utc).isoformat(),
        scope='All parseable JSON under outputs and data up to30MB, excluding phase024; plus all local gameinfo.ini. Metadata fields and sequence identifiers retained only.',
        numeric_prior_game_ids=sorted(by_game,key=int),prior_game_files=by_game,
        prior_sequence_files=by_sequence,source_group_names=sorted(groups),files=files,ini_files=ini_files,skipped_over_30mb=skipped,
        challenge2023_exposure_correction={'SNMOT-013':by_sequence.get('SNMOT-013',[]),'SNMOT-186':by_sequence.get('SNMOT-186',[])},
        selected_group_overlap=[],
        local_training_games=['4','6'],local_development_validation_games=['9'],
        caveat='Numeric IDs2/5 inferred from ordered legacy sequence groups, not certified by provider gameinfo. Local unknown-source videos are Barcelona/Bayern-family highlights and are visually distinct. Base-checkpoint pretraining provenance is unknown; no unseen-pretraining claim.')


def load(index, name):
    if not (name=='sequences_info.json' or re.fullmatch(r'SNGS-\d{3}/img1/\d{6}\.jpg',name)):
        raise ValueError('Only source metadata and raw original JPG downloads are permitted')
    return source.load_entry('valid',index[name])


def verify_source_bytes(sources, audit):
    prior_hashes = set()
    for record in audit['files']:
        text = (PROJECT_ROOT / record['path']).read_text(encoding='utf-8-sig')
        prior_hashes.update(re.findall(r'(?i)\b[0-9a-f]{64}\b', text))
    prior_hashes = {value.lower() for value in prior_hashes}
    matches = []; source_rows = []
    for spec in sources:
        manifest = json.loads(Path(spec['source_manifest']).read_text(encoding='utf-8'))
        overlap = [row['provider_frame'] for row in manifest['frames'] if row['sha256'] in prior_hashes]
        if spec['source_sha256'] in prior_hashes: matches.append(spec['id'] + ':encoded_video')
        matches.extend(f"{spec['id']}:jpg{frame}" for frame in overlap)
        source_rows.append(dict(id=spec['id'], checked_original_jpg_hashes=len(manifest['frames']),
            unique_original_jpg_hashes=len({row['sha256'] for row in manifest['frames']}),
            duplicate_original_frame_hashes_in_prior_metadata=overlap,
            encoded_video_hash_in_prior_metadata=spec['source_sha256'] in prior_hashes))
    result = dict(schema='source_byte_novelty024', prior_metadata_files=len(audit['files']),
        distinct_prior_sha256_strings=len(prior_hashes), sources=source_rows, overlaps=matches,
        limitation='Exact SHA256 match search across prior metadata; absence of duplicates alone cannot prove match independence. Combined with source group audit and distinct raw match fingerprints.')
    write(ROOT/'source_byte_novelty.json',result)
    if matches: raise ValueError('New source bytes overlap prior source metadata')
    return sha(ROOT/'source_byte_novelty.json')


def main():
    started=time.perf_counter();ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'plan.json').exists():raise FileExistsError('Existing phase024 source plan preserved')
    audit=audit_prior();write(ROOT/'exposure_audit.json',audit)
    source.URL_ROOT=URL.rsplit('/',1)[0];source.SIZES['valid']=ARCHIVE_BYTES
    with zipfile.ZipFile(source.RemoteZip(URL,ARCHIVE_BYTES)) as archive:index={i.filename:i for i in archive.infolist()}
    sequence_meta=load(index,'sequences_info.json');(ROOT/'gsr_sequences_info.json').write_bytes(sequence_meta)
    metadata=json.loads(sequence_meta)
    names={r['name']:r for r in metadata['validation']}
    picks=[]
    for spec in SELECTED:
        seq=spec['sequence'];entries=sorted((i for n,i in index.items() if n.startswith(seq+'/img1/') and n.endswith('.jpg')),key=lambda i:i.filename)
        if len(entries)!=750 or names[seq]['n_frames']!=750:raise ValueError('Expected complete30second sequence')
        if [int(Path(i.filename).stem) for i in entries]!=list(range(1,751)):raise ValueError('Nonconsecutive source frames')
        planned=sum(i.compress_size+1024 for i in entries)
        if planned>225_000_000:raise ValueError('Per-clip source download budget exceeded')
        picks.append((spec,entries,planned))
    if sum(item[2] for item in picks)>450_000_000:raise ValueError('Combined bounded download budget exceeded')
    frozen=dict(schema='source_selection024',frozen_utc=datetime.now(timezone.utc).isoformat(),dataset=DATASET,revision=REVISION,official_partition='validation',archive_file='valid.zip',archive_bytes=ARCHIVE_BYTES,archive_url=URL,
        audit_sha256=sha(ROOT/'exposure_audit.json'),metadata_sha256=sha(ROOT/'gsr_sequences_info.json'),
        selected=[dict(**spec,provider_game_id=None,game_identity_status='inferred_from_sequence_group_and_distinct_raw_match_fingerprint',count=750,fps=25,start_frame=0,relative_start_seconds=0,relative_end_seconds_exclusive=30,match_clock=None,download_bytes_planned=planned) for spec,_,planned in picks],
        selection='First numbered sequence from each eligible visually compatible game group. Groups021_039 and078_096 selected after raw frame1/376/750 scouting. Group040_059 first clip rejected only for yellow-vs-white/green kits outside existing blue/dark-vs-white preference. SNMOT001/171 scouted then rejected because prior013/186 exposed those games. No model scores inspected.',
        source_only_scout_frames=[1,376,750],cuts_policy='Keep every original frame of each full30second sequence; no cut removal, outcome-based resampling or window trimming.',
        selection_bias='Purposive compatible-kit main-camera sample; first021 is kickoff. Results are two short game windows, not a representative match/population accuracy estimate.',
        gt_coordinates_downloaded=False,labels_game_state_downloaded=False,nn_inference_performed=False,docs=DOCS)
    write(ROOT/'frozen_selection.json',frozen)
    sources=[]
    for spec,entries,planned in picks:
        seq=spec['sequence'];dest=ROOT/seq;(dest/'images').mkdir(parents=True,exist_ok=True)
        def fetch(entry):
            n=int(Path(entry.filename).stem);out=dest/'images'/f'{n:06}.jpg'
            if not out.exists():
                scout=ROOT/'scout'/f'{seq}_{n:06}.jpg'
                if scout.exists():shutil.copyfile(scout,out)
                else:out.write_bytes(load(index,entry.filename))
            data=out.read_bytes()
            if len(data)!=entry.file_size or source.zlib.crc32(data)!=entry.CRC:raise ValueError('Cached/downloaded member CRC mismatch')
            return dict(provider_frame=n,source_frame=n-1,image=str(out.relative_to(dest)),sha256=hashlib.sha256(data).hexdigest(),zip_crc32=f'{entry.CRC:08x}',zip_compressed_bytes=entry.compress_size)
        rows=[];tick=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            for row in pool.map(fetch,entries):
                rows.append(row)
                if len(rows)%100==0:print(seq,'downloaded',len(rows),'elapsed',round(time.perf_counter()-tick,1),flush=True)
        writer=cv2.VideoWriter(str(dest/'source.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(1920,1080))
        if not writer.isOpened():raise OSError('MP4 writer unavailable')
        cuts=[];previous=None
        for row in rows:
            frame=cv2.imread(str(dest/row['image']))
            if frame is None or frame.shape!=(1080,1920,3):raise ValueError('Invalid source JPG')
            small=cv2.resize(frame,(160,90));hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
            hist=cv2.calcHist([hsv],[0,1],None,[32,32],[0,180,0,256]);cv2.normalize(hist,hist)
            if previous is not None:
                score=float(cv2.compareHist(previous,hist,cv2.HISTCMP_BHATTACHARYYA))
                if score>.55:cuts.append(dict(source_frame=row['source_frame'],histogram_distance=score))
            previous=hist;writer.write(frame)
        writer.release()
        cap=cv2.VideoCapture(str(dest/'source.mp4'));decoded=0
        if cap.get(cv2.CAP_PROP_FPS)!=25:raise ValueError('Encoded FPS mismatch')
        while True:
            ok,frame=cap.read()
            if not ok:break
            decoded+=1
        cap.release()
        if decoded!=750:raise ValueError('Encoded frame count mismatch')
        identity=dict(**spec,provider_game_id=None,game_identity_status='inferred_not_provider_certified')
        manifest=dict(schema='original_source_manifest024',dataset=DATASET,revision=REVISION,official_partition='validation',archive_url=URL,
            **identity,source_sha256=sha(dest/'source.mp4'),source_video_codec='mp4v encoding of original JPG frames',width=1920,height=1080,fps=25,count=750,frames=rows,download_bytes_planned=planned,
            original_jpgs_preserved=True,gt_coordinates_loaded=False,labels_game_state_downloaded=False,
            scene_cut_candidates=cuts,scene_cut_threshold=.55,cut_check='Adjacent-frame HSV histogram proposals only; broad pans can trigger false positives. All frames retained.',download_encode_verify_wall_seconds=time.perf_counter()-tick)
        write(dest/'manifest.json',manifest)
        sources.append(dict(id=seq.lower().replace('-',''),video=str((dest/'source.mp4').resolve()),source_sha256=manifest['source_sha256'],start_frame=0,count=750,fps=25,width=1920,height=1080,
            **identity,relative_start_seconds=0,relative_end_seconds_exclusive=30,match_clock=None,source_manifest=str((dest/'manifest.json').resolve()),source_manifest_sha256=sha(dest/'manifest.json'),scene_cut_candidates=cuts,
            selection_note='Frozen source-only compatible-kit selection on an unused local game group; no inference or GT used. Exact game ID is inferred. Entire fixed sequence kept.'))
        print('READY',seq,manifest['source_sha256'],flush=True)
    plan=dict(schema='control_review_plan021',title='Phase024 two new local match groups',sources=sources,samples=[],
        source_selection_sha256=sha(ROOT/'frozen_selection.json'),exposure_audit_sha256=sha(ROOT/'exposure_audit.json'),official_dataset=DATASET,official_revision=REVISION,official_partition='validation',
        selected_before_inference=True,gt_coordinates_loaded=False,model_or_threshold_changes=False,source_total_frames=1500,source_total_seconds=60,
        download_bytes_planned=sum(item[2] for item in picks),source_preparation_wall_seconds=time.perf_counter()-started,
        limits='New to this local training/validation/evaluation inventory; game IDs2/5 inferred, provider IDs unavailable. Unknown base-checkpoint pretraining overlap. Kit/camera selection bias disclosed. No match-clock metadata downloaded. Two fixed30second windows are not full-match or general accuracy evidence.')
    plan['source_byte_novelty_audit_sha256'] = verify_source_bytes(sources,audit)
    plan['legacy_sequence_crosswalk'] = [{'source_sequence':s['sequence'],'legacy_tracking_sequence':'SNMOT-'+s['sequence'][-3:],'status':'same_numbered_legacy_sequence_group_inferred','provider_game_id':None,'inferred_game_id':s['inferred_game_id']} for s in sources]
    plan['crosswalk_primary_reference'] = 'https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Somers_SoccerNet_Game_State_Reconstruction_End-to-End_Athlete_Tracking_and_Identification_on_CVPRW_2024_paper.pdf'
    write(ROOT/'plan.json',plan)
    print('PLAN',ROOT/'plan.json',flush=True)

if __name__=='__main__':main()
