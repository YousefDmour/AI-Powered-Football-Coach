"""Compare the new training candidate against frozen local/external references."""
from . import run_ball_pilot as p
from vision.track_ball import run
from vision.evaluate_ball import evaluate
import pandas as pd


def main():
    experiment=p.WORK/'pilot_010_medium_expanded';model=experiment/'training/weights/best.pt'
    if not (experiment/'trained_checkpoint.json').is_file():raise ValueError('Training checkpoint not finalized')
    if p.digest(model)!=p.read_json(experiment/'trained_checkpoint.json')['sha256']:raise ValueError('Checkpoint changed')
    root=p.ROOT/'outputs/vision';cases=[]
    external=root/'provider_validation_187';local=root/'validation_nov20'
    cases.append(('provider',external/'source.mp4',external/'current/players/tracks.csv',external/'current/ball/ball_tracks.csv',p.read_json(external/'labels.json')['frames'],300))
    cases.append(('local',local/'new_attack.mp4',local/'current/players/tracks.csv',local/'current/ball/ball_tracks.csv',p.read_json(local/'blind_labels.json')['frames'],350))
    negative=root/'validation_absence'
    for second in (75,94,224):
        cases.append((f'absence_{second}',negative/f'clip_{second}.mp4',None,negative/f'ball_{second}/ball_tracks.csv',p.read_json(negative/f'labels_{second}.json')['frames'],25))
    report=dict(model_sha256=p.digest(model),cases={},limits='Candidate comparison on previously reviewed development/evaluation windows. No full-match accuracy or real-time claim; broader regression required before default promotion.')
    for name,video,players,baseline,labels,count in cases:
        out=experiment/'evaluation'/name
        table,meta=run(video=video,output=out,model=model,max_frames=count,players_csv=players,search='association_verified',ball_class=0,imgsz=960,recover_closeups=True)
        old=evaluate(pd.read_csv(baseline),labels);new=evaluate(table,labels)
        report['cases'][name]=dict(baseline=old,candidate=new,source_sha256=p.digest(video))
        print(name,{k:new[k] for k in ('correct_centers','wrong_centers_on_visible_frames','false_visible_on_not_visible_frames')},flush=True)
        p.write_json(experiment/'evaluation_report.json',report)
    checks=[]
    for r in report['cases'].values():
        a,b=r['baseline'],r['candidate']
        checks.append(b['correct_centers']>=a['correct_centers'] and b['wrong_centers_on_visible_frames']<=a['wrong_centers_on_visible_frames'] and b['false_visible_on_not_visible_frames']<=a['false_visible_on_not_visible_frames'])
    report['all_compared_cases_non_regressing']=all(checks)
    report['default_promoted']=False
    p.write_json(experiment/'evaluation_report.json',report)


if __name__=='__main__':main()
