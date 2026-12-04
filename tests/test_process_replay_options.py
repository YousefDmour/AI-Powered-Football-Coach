"""Full replay CLI rejects incompatible experiments before running inference."""
import json
import sys
from pathlib import Path
import pytest
from vision import process_replay

@pytest.mark.parametrize('options',[
    ['--ball-patch-config','release.json'],
    ['--ball-patch-config','release.json','--ball-fusion','--no-ball-edge-guard'],
    ['--ball-fusion-model','recovery.pt'],
    ['--ball-patch-config','release.json','--ball-patch-recovery','--ball-fusion'],
])
def test_invalid_release_routing_stops_before_creating_outputs(tmp_path,monkeypatch,options):
    output=tmp_path/'replay';monkeypatch.setattr(sys,'argv',['process_replay','video.mp4',str(output),*options])
    with pytest.raises(SystemExit) as error:process_replay.main()
    assert error.value.code==2 and not output.exists()


def test_explicit_classifier_and_recovery_are_passed_to_full_replay(tmp_path,monkeypatch):
    from vision import team_tracking,track_ball,video_dashboard
    files={key:tmp_path/name for key,name in [('source','video.mp4'),('primary','primary.pt'),('recovery','recovery.pt'),('config','release.json')]}
    for path in files.values():path.write_bytes(b'fixture input; inference is stubbed')
    output=tmp_path/'replay';calls={}
    def people(**kwargs):
        calls['people']=kwargs;folder=kwargs['output'];folder.mkdir(parents=True)
        (folder/'summary.json').write_text(json.dumps(dict(processed_frames=3)))
    def ball(**kwargs):calls['ball']=kwargs
    monkeypatch.setattr(team_tracking,'run',people);monkeypatch.setattr(track_ball,'run',ball)
    monkeypatch.setattr(video_dashboard,'prepare',lambda *args:calls.update(bundle=args))
    monkeypatch.setattr(sys,'argv',['process_replay',str(files['source']),str(output),'--frames','3',
        '--ball-model',str(files['primary']),'--ball-fusion','--ball-fusion-model',str(files['recovery']),
        '--ball-patch-config',str(files['config']),'--no-control-context'])
    process_replay.main()
    assert calls['ball']['fusion_model']==files['recovery'] and calls['ball']['patch_config']==files['config']
    assert calls['ball']['quality_mode']=='edge' and calls['ball']['fusion_policy']=='demand'
    assert calls['ball']['max_frames']==3 and calls['people']['identity_stitch'] and calls['people']['pitch_filter']
    assert calls['bundle'][1]==output/'ball'/'ball_tracks.csv'
