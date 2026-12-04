"""Compare actual optional patch runtime with the frozen cached experiment."""
from experiments.ball import run_ball_pilot as p
from vision.track_ball import run
import pandas as pd


def main():
    root=p.ROOT/'outputs/vision/patch_018';report={}
    for name,baseline,expected in [
        ('development',p.ROOT/'outputs/vision/integrated_016/baseline/ball',root/'development_component/trial.csv'),
        ('reserved192',root/'reserved192/baseline/ball',root/'reserved192/evaluation/component_fp_one_percent/trial.csv'),
        ('absence75',p.ROOT/'outputs/vision/accuracy_013/absence_75',p.ROOT/'outputs/vision/accuracy_013/absence_75/ball_tracks.csv')]:
        out=root/('runtime_'+name)/'ball'
        if out.exists():raise FileExistsError(out)
        summary=p.read_json(baseline/'summary.json')
        run(video=summary['source'],output=out,model=summary['model'],max_frames=summary['processed_frames'],start_frame=summary['source_start_frame'],players_csv=summary.get('cached_players_csv'),search='association_verified',ball_class=0,imgsz=960,recover_closeups=True,fusion_model=summary['fusion_model'],fusion_policy='demand',quality_recovery=True,quality_mode='edge',patch_config=p.WORK/'patch_018/experimental_config.json')
        actual=pd.read_csv(out/'ball_tracks.csv');wanted=pd.read_csv(expected);fields=['source_frame','state','x','y']
        pd.testing.assert_frame_equal(actual[fields],wanted[fields],check_dtype=False,check_exact=False,rtol=0,atol=1e-10)
        base=pd.read_csv(baseline/'ball_tracks.csv');mask=base.state.eq('observed')
        pd.testing.assert_frame_equal(actual.loc[mask,fields].reset_index(drop=True),base.loc[mask,fields].reset_index(drop=True),check_dtype=False,check_exact=False,rtol=0,atol=1e-10)
        maximum=float((actual[['x','y']]-wanted[['x','y']]).abs().max().max()) if actual.state.eq('observed').any() else 0.
        report[name]=dict(passed=True,source_sha256=summary['source_sha256'],baseline_tracks_sha256=p.digest(baseline/'ball_tracks.csv'),expected_sha256=p.digest(expected),actual_sha256=p.digest(out/'ball_tracks.csv'),processed_frames=len(actual),patch_added_frames=int(actual.origin.eq('scored_ball_recovery_018').sum()),baseline_observed_positions_unchanged=True,maximum_expected_coordinate_difference=maximum)
        p.write_json(root/'runtime_equivalence.json',report);print('runtime equivalent',name,report[name]['patch_added_frames'],flush=True)
    return report

if __name__=='__main__':main()
