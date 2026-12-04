"""Freeze the selected development tracker and evaluate reserved/manual cases."""
from experiments.ball import run_ball_pilot as p
from experiments.player_tracking.score_candidates import references
from experiments.player_tracking.run_candidates import CONFIGS

from vision.team_tracking import run
from vision.player_tracking_metrics import evaluate
from vision.evaluate_tracking import evaluate as sparse_evaluate
import pandas as pd


def main():
    root=p.ROOT/'outputs/vision/player_tracking_015';scores=p.read_json(root/'provider_scores.json');base=scores['baseline']
    configs=dict(CONFIGS,spatial_only=dict(conf=.1,tracker_type='botsort',tracker_overrides=dict(fuse_score=False)),no_gmc=dict(conf=.1,tracker_type='botsort',tracker_overrides=dict(gmc_method='none')))
    allowed=[]
    for name,s in scores.items():
        if name=='baseline':continue
        if s['id_switches']<base['id_switches'] and s['fragments']<=base['fragments'] and s['detection_recall']>=base['detection_recall']-.005 and s['detection_precision']>=base['detection_precision']-.01 and s['identity_purity']>=base['identity_purity']:
            allowed.append(name)
    selected=min(allowed,key=lambda n:(scores[n]['id_switches'],scores[n]['fragments'],-scores[n]['detection_recall'])) if allowed else 'baseline'
    plan=root/'selection.json'
    if plan.exists():raise FileExistsError('Selection already frozen')
    p.write_json(plan,dict(selected=selected,configuration=configs[selected],development='SNMOT-187',reserved='SNMOT-149',selection_policy='Fewer ID switches and no worse fragmentation/purity; detection recall tolerance0.5pp, precision tolerance1pp. Minimum switches among passing configurations. Fixed before reserved/manual scoring.'))
    report={}
    labels,meta=references(149)
    for name,config in [('baseline',CONFIGS['baseline']),('selected',configs[selected])]:
        out=root/'reserved'/name
        run(video=p.ROOT/'outputs/vision/provider_validation_149/source.mp4',output=out,max_frames=200,**config)
        report[name]=evaluate(pd.read_csv(out/'tracks.csv'),labels,evaluated_frames=range(200),scene_cuts=p.read_json(out/'summary.json')['scene_cuts'])
        print('reserved',name,{k:report[name][k] for k in ('matched_boxes','id_switches','fragments','identity_purity','detection_recall','detection_precision')},flush=True)
        p.write_json(root/'reserved_scores.json',report)
    source=p.ROOT/'data/videos/sample.mp4';frozen=p.read_json(p.ROOT/'data/validation/heldout_300_539.json')
    if p.digest(source)!=frozen['sha256']['data/videos/sample.mp4']:raise ValueError('Manual source hash mismatch')
    manual=p.read_json(p.ROOT/'data/annotations/heldout_players_300_539.json')['frames'];sparse={}
    for name,config in [('baseline',CONFIGS['baseline']),('selected',configs[selected])]:
        out=root/'manual'/name
        run(video=source,output=out,max_frames=240,start_frame=300,**config)
        sparse[name]=sparse_evaluate(pd.read_csv(out/'tracks.csv'),manual)
        print('manual',name,{k:sparse[name][k] for k in ('matched_boxes','correct_kit_labels','observed_player_id_changes','player_identity_transitions_checked')},flush=True)
        p.write_json(root/'manual_scores.json',sparse)


if __name__=='__main__':main()
