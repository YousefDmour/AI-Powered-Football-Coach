"""Named enhanced profile remains portable and rejects unvalidated weights."""
import json
import sys
import pytest
from vision import ball_profiles,process_replay


def fixture(tmp_path,monkeypatch):
    config=tmp_path/'config';config.mkdir();roles={};pins={}
    for role in ('primary','fusion','auxiliary','classifier'):
        path=tmp_path/(role+'.pt');path.write_bytes(role.encode());pins[role]=ball_profiles.digest(path)
        roles[role]=dict(path=path.name,sha256=pins[role])
    profile=dict(schema='football_ball_profile_v1',name='enhanced',imgsz=960,fusion_policy='demand',edge_guard=True,recover_closeups=True,patch_config='config/patch.json',**roles)
    patch=dict(schema='ball_patch_recovery_018',checkpoint='../classifier.pt',checkpoint_sha256=pins['classifier'],primary_sha256=pins['primary'],fusion_sha256=pins['fusion'],appearance_threshold=.9907416701316833)
    (config/'ball_enhanced_019.json').write_text(json.dumps(profile));(config/'patch.json').write_text(json.dumps(patch));monkeypatch.setattr(ball_profiles,'KNOWN_MODELS',pins)
    return profile,patch


def test_portable_profile_binds_model_roles_and_relative_classifier(tmp_path,monkeypatch):
    fixture(tmp_path,monkeypatch);loaded=ball_profiles.load_enhanced(tmp_path)
    assert loaded['classifier']==tmp_path/'classifier.pt' and loaded['patch_config']==tmp_path/'config/patch.json'


def test_same_path_model_replacement_is_rejected(tmp_path,monkeypatch):
    fixture(tmp_path,monkeypatch);(tmp_path/'auxiliary.pt').write_bytes(b'new untested model')
    with pytest.raises(ValueError,match='hash mismatch'):ball_profiles.load_enhanced(tmp_path)


def test_self_consistent_new_checkpoint_still_is_not_the_validated_profile(tmp_path,monkeypatch):
    profile,_=fixture(tmp_path,monkeypatch);path=tmp_path/'auxiliary.pt';path.write_bytes(b'replacement')
    profile['auxiliary']['sha256']=ball_profiles.digest(path);(tmp_path/'config/ball_enhanced_019.json').write_text(json.dumps(profile))
    with pytest.raises(ValueError,match='not validated'):ball_profiles.load_enhanced(tmp_path)


def test_changed_appearance_policy_is_rejected(tmp_path,monkeypatch):
    _,patch=fixture(tmp_path,monkeypatch);patch['appearance_threshold']=.9;(tmp_path/'config/patch.json').write_text(json.dumps(patch))
    with pytest.raises(ValueError,match='binding mismatch'):ball_profiles.load_enhanced(tmp_path)

@pytest.mark.parametrize('options',[['--no-ball-edge-guard'],['--no-closeup-recovery'],['--fusion-policy','full'],['--ball-patch-recovery']])
def test_profile_conflicts_stop_before_model_or_output_access(tmp_path,monkeypatch,options):
    output=tmp_path/'out';monkeypatch.setattr(sys,'argv',['process','video.mp4',str(output),'--ball-profile','enhanced',*options])
    with pytest.raises(SystemExit) as error:process_replay.main()
    assert error.value.code==2 and not output.exists()
