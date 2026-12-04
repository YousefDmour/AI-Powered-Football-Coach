import yaml
import pytest
from vision.track_players import build_tracker_config


def test_tracker_overrides_preserve_low_band_and_explicit_buffer(tmp_path):
    path=build_tracker_config('botsort',90,tmp_path,dict(with_reid=True,model='auto',proximity_thresh=.1))
    config=yaml.safe_load(open(path))
    assert config['with_reid'] and config['model']=='auto'
    assert config['proximity_thresh']==.1
    assert config['track_low_thresh']==.1 and config['track_buffer']==90


def test_unknown_keys_do_not_silently_change_tracking(tmp_path):
    with pytest.raises(ValueError):build_tracker_config('botsort',90,tmp_path,dict(typo_threshold=.1))


def test_packaged_config_without_overrides_remains_available(tmp_path):
    assert build_tracker_config('bytetrack',None,tmp_path)=='bytetrack.yaml'
