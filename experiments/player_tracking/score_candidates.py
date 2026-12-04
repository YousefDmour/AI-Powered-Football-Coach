"""Score fixed person tracker candidates against provider identities, not ID counts."""
from experiments.ball import run_ball_pilot as p
from vision.player_tracking_metrics import evaluate
import pandas as pd
import csv
import configparser


def references(sequence):
    root = p.ROOT / f'outputs/vision/provider_validation_{sequence}'
    meta = p.read_json(root / 'manifest.json')
    if (p.digest(root / 'source.mp4') != meta['source_sha256']
            or p.digest(root / 'provider_gt.txt') != meta['provider_gt_sha256']):
        raise ValueError('Provider source or annotations changed')
    metadata_path = root / 'gameinfo.ini'
    ini = configparser.ConfigParser(interpolation=None)
    if not ini.read(metadata_path, encoding='utf-8-sig') or not ini.has_section('Sequence'):
        raise ValueError('Provider role metadata is required')
    info = ini['Sequence']
    if (info.get('name') != meta['sequence']
            or info.get('gameid') != str(meta['game_id'])):
        raise ValueError('Provider role metadata belongs to a different sequence or game')
    allowed_roles = {'ball', 'referee', 'player team left', 'player team right',
                     'goalkeeper team left', 'goalkeeper team right'}
    role_aliases = {'goalkeepers team left': 'goalkeeper team left',
                    'goalkeepers team right': 'goalkeeper team right'}
    roles = {}
    for key, value in info.items():
        if not key.startswith('trackletid_'):
            continue
        identity = key.removeprefix('trackletid_')
        role = value.split(';')[0].strip().lower()
        role = role_aliases.get(role, role)
        if not identity.isdigit() or int(identity) <= 0 or role not in allowed_roles:
            raise ValueError(f'Invalid provider tracklet role metadata: {key}={value}')
        roles[int(identity)] = role
    if not roles:
        raise ValueError('Provider tracklet roles are required')
    if info.get('num_tracklets') is not None and int(info['num_tracklets']) != len(roles):
        raise ValueError('Provider tracklet role count does not match metadata')
    # Record the role source in results without rewriting the frozen manifest.
    role_digest = p.digest(metadata_path)
    if meta.get('gameinfo_sha256', role_digest) != role_digest:
        raise ValueError('Frozen provider role metadata changed')
    meta = dict(meta, gameinfo_sha256=role_digest)
    rows = []
    count = len(meta['frames'])
    for row in csv.reader((root / 'provider_gt.txt').read_text().splitlines()):
        n, person = int(row[0]) - 1, int(row[1])
        if not 0 <= n < count:
            continue
        if person not in roles:
            raise ValueError(f'Missing provider role for person {person}')
        role = roles[person]
        if role == 'ball':
            continue
        x, y, w, h = map(float, row[2:6])
        if w <= 0 or h <= 0:
            continue
        rows.append(dict(source_frame=n, person_id=str(person),
                         x1=x, y1=y, x2=x+w, y2=y+h, role=role))
    return rows, meta


def main():
    root=p.ROOT/'outputs/vision/player_tracking_015';labels,meta=references(187);report={}
    for name in ('baseline','low_band','bytetrack','native_reid','spatial_only','no_gmc','ocsort','fasttrack','tracktrack'):
        path=root/'provider'/name
        if not (path/'summary.json').exists():continue
        summary=p.read_json(path/'summary.json')
        if summary['source_sha256']!=meta['source_sha256']:raise ValueError('Tracker source mismatch')
        score=evaluate(pd.read_csv(path/'tracks.csv'),labels,evaluated_frames=range(len(meta['frames'])),scene_cuts=summary['scene_cuts'])
        score['source_sha256']=meta['source_sha256'];score['provider_gt_sha256']=meta['provider_gt_sha256'];score['gameinfo_sha256']=meta['gameinfo_sha256'];score['tracker_summary']=summary
        report[name]=score
        print(name,{k:score[k] for k in ('ground_truth_boxes','matched_boxes','detection_recall','detection_precision','id_switches','fragments','identity_purity','identity_collisions')},flush=True)
    p.write_json(root/'provider_scores.json',report)


if __name__=='__main__':main()
