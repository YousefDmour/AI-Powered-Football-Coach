"""Freeze and evaluate targeted quality changes before viewing reserved labels."""
from . import run_ball_pilot as p
from vision.track_ball import run
from vision.team_tracking import run as people
from vision.evaluate_ball import evaluate
import pandas as pd


def main():
    root=p.ROOT/'outputs/vision/accuracy_013';model=p.WORK/'pilot_007_medium/training/weights/best.pt';secondary=p.WORK/'pilot_010_medium_expanded/training/weights/best.pt'
    held=p.ROOT/'outputs/vision/provider_validation_149';manifest=p.read_json(held/'manifest.json')
    train=p.read_json(p.WORK/'pilot_010_medium_expanded/split.json')['frames'];hashes={r['image_sha256'] for r in train}
    if any(r['sha256'] in hashes for r in manifest['frames']):raise ValueError('Reserved/training image overlap')
    if manifest['game_id'] in ('4','5','6'):raise ValueError('Reserved game overlaps training/validation groups')
    plan=dict(reserved_sequence='SNMOT-149',reserved_game=manifest['game_id'],source_sha256=manifest['source_sha256'],rules_fixed_before_evaluation=True,primary_sha256=p.digest(model),recovery_sha256=p.digest(secondary),horizontal_margin_pixels=1,off_pitch=dict(min_confidence=.2,strong_confidence=.35,agreement_pixels=8,confirmations=3,max_step=85),runtime_code_sha256={name:p.digest(p.ROOT/'vision'/name) for name in ('ball_quality.py','airborne_recovery.py','track_ball.py')},limits='Sequence-level reserved evaluation from game8, which has other previously evaluated clips. No threshold changes on this sequence.')
    if (root/'reserved_plan.json').exists():raise FileExistsError('Evaluation plan already fixed')
    p.write_json(root/'reserved_plan.json',plan)
    people(video=held/'source.mp4',output=root/'reserved_players',max_frames=len(manifest['frames']))
    report={}
    def evaluate_case(name,video,players,count,labels,quality,mode='full',baseline=None):
        table,meta=run(video=video,output=root/name,model=model,max_frames=count,players_csv=players,search='association_verified',ball_class=0,imgsz=960,recover_closeups=True,fusion_model=secondary,fusion_policy='demand',quality_recovery=quality,quality_mode=mode)
        result=evaluate(table,labels);entry=dict(score=result,summary=meta)
        if baseline is not None:entry['baseline']=evaluate(pd.read_csv(baseline),labels)
        report[name]=entry;p.write_json(root/'evaluation_report.json',report)
        print(name,{k:result[k] for k in ('correct_centers','wrong_centers_on_visible_frames','false_visible_on_not_visible_frames')},flush=True)
    labels=p.read_json(held/'labels.json')['frames'];count=len(manifest['frames'])
    evaluate_case('reserved_baseline',held/'source.mp4',root/'reserved_players/tracks.csv',count,labels,False)
    evaluate_case('reserved_quality',held/'source.mp4',root/'reserved_players/tracks.csv',count,labels,True,baseline=root/'reserved_baseline/ball_tracks.csv')
    dev=p.ROOT/'outputs/vision/provider_validation_187'
    evaluate_case('edge_only',dev/'source.mp4',dev/'current/players/tracks.csv',300,p.read_json(dev/'labels.json')['frames'],True,mode='edge',baseline=p.ROOT/'outputs/vision/fusion_demand_012/provider/ball_tracks.csv')
    negatives=p.ROOT/'outputs/vision/validation_absence'
    for n in (75,94,224):
        evaluate_case(f'absence_{n}',negatives/f'clip_{n}.mp4',None,25,p.read_json(negatives/f'labels_{n}.json')['frames'],True,baseline=p.WORK/f'pilot_010_medium_expanded/evaluation/absence_{n}/ball_tracks.csv')
    local=p.ROOT/'outputs/vision/video_dashboard_minute_001/segment.mp4'
    labels=[r['label'] for r in p.read_json(p.WORK/'recovery_007/medium_cached.json')['datasets']['local']['cache'] if r['label']]
    evaluate_case('local_minute',local,p.ROOT/'outputs/vision/replay_pipeline_full/players/tracks.csv',600,labels,True,baseline=p.ROOT/'outputs/vision/fusion_demand_012/local_demand/ball_tracks.csv')


if __name__=='__main__':main()
