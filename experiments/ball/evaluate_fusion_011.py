"""Score primary-first ball fusion over aligned saved measurements."""
from . import run_ball_pilot as p
from vision.ball_fusion import BallFusion
from vision.evaluate_ball import evaluate
import pandas as pd


def fuse(a,b,cuts):
    if a.source_frame.tolist()!=b.source_frame.tolist():raise ValueError('Fusion timelines differ')
    f=BallFusion();rows=[]
    for x,y in zip(a.to_dict('records'),b.to_dict('records')):
        n=int(x['source_frame']);rows.append({**f.update(n,x,y,n in cuts),'source_frame':n})
    return pd.DataFrame(rows)


def main():
    root=p.ROOT/'outputs/vision';experiment=p.WORK/'pilot_010_medium_expanded';out=root/'fusion_011';out.mkdir(exist_ok=True)
    cases=[]
    for name,base,labels,candidate in [
      ('provider',root/'provider_validation_187/current/ball',root/'provider_validation_187/labels.json','provider'),
      ('local_sparse',root/'validation_nov20/current/ball',root/'validation_nov20/blind_labels.json','local')]:
        secondary=experiment/'evaluation'/candidate
        a,b=p.read_json(base/'summary.json'),p.read_json(secondary/'summary.json')
        if any(a[k]!=b[k] for k in ('source_sha256','source_fps','source_start_frame','processed_frames')):raise ValueError('Source mismatch')
        if p.digest(p.Path(a['source']))!=a['source_sha256']:raise ValueError('Video changed')
        cases.append((name,base/'ball_tracks.csv',secondary/'ball_tracks.csv',p.read_json(labels)['frames'],a['scene_cuts']))
    for second in (75,94,224):
        base=root/f'validation_absence/ball_{second}';candidate=experiment/f'evaluation/absence_{second}'
        a,b=p.read_json(base/'summary.json'),p.read_json(candidate/'summary.json')
        if a['source_sha256']!=b['source_sha256']:raise ValueError('Negative source mismatch')
        cases.append((f'absence_{second}',base/'ball_tracks.csv',candidate/'ball_tracks.csv',p.read_json(root/f'validation_absence/labels_{second}.json')['frames'],[]))
    for name in ('SNMOT-128','SNMOT-150','SNMOT-200'):
        folder=experiment/'regression_tables'/name;reference=p.read_json(folder/'labels.json')
        cases.append((name,folder/'primary.csv',folder/'recovery.csv',reference['frames'],reference['scene_cuts']))
    base=root/'replay_pipeline_full/ball_closeup_trial';candidate=experiment/'evaluation/local_minute'
    reference=p.read_json(p.WORK/'recovery_007/medium_cached.json')['datasets']['local']['cache']
    cases.append(('local_reviewed',base/'ball_tracks.csv',candidate/'ball_tracks.csv',[r['label'] for r in reference if r['label']],p.read_json(base/'summary.json')['scene_cuts']))
    report=dict(parameters=dict(confidence=.2,confirmations=3,max_step=85),cases={},limits='Exploratory fusion tuned on prior development/evaluation cases. Exact measured outputs only. No full-match or independent possession accuracy claim.')
    checks=[]
    for name,a,b,labels,cuts in cases:
        primary,recovery=pd.read_csv(a),pd.read_csv(b);merged=fuse(primary,recovery,set(cuts))
        merged.to_csv(out/f'{name}.csv',index=False)
        baseline=evaluate(primary,labels);result=evaluate(merged,labels)
        checks.append(result['correct_centers']>=baseline['correct_centers'] and result['wrong_centers_on_visible_frames']<=baseline['wrong_centers_on_visible_frames'] and result['false_visible_on_not_visible_frames']<=baseline['false_visible_on_not_visible_frames'])
        report['cases'][name]=dict(primary_csv=str(a.resolve()),recovery_csv=str(b.resolve()),references=labels,scene_cuts=cuts,baseline=baseline,fused=result,primary_sha256=p.digest(a),recovery_sha256=p.digest(b),added_frames=int(merged.origin.eq('expanded_recovery').sum()))
        print(name,{k:result[k] for k in ('correct_centers','wrong_centers_on_visible_frames','false_visible_on_not_visible_frames')},flush=True)
    report['all_cases_non_regressing']=all(checks)
    p.write_json(out/'report.json',report)


if __name__=='__main__':main()
