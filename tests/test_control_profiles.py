"""Profile selection stays opt-in and serialized provenance fails closed."""
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from vision import control_profiles
from vision.control_profiles import (control_profile_metadata, create_control,
                                     profile_inventory, validate_timeline_profile)
from vision.possession import Possession


def _sha(parameters):
    return hashlib.sha256(json.dumps(parameters, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def test_default_returns_exact_baseline_and_never_imports_temporal(monkeypatch):
    def unexpected_import(name):
        raise AssertionError('Standard control must not import temporal control')

    monkeypatch.setattr(control_profiles, 'import_module', unexpected_import)
    policy = create_control(25)
    original = Possession(25)
    assert type(policy) is Possession
    assert policy.__dict__ == original.__dict__
    person = dict(track_id='a', team='team_a', x1=10, x2=30, y1=10, y2=60)
    for ball, cut in [({'x': 20, 'y': 60}, False)] * 4 + [(None, False), ({'x': 20, 'y': 60}, True)]:
        assert policy.update(ball, [person], cut=cut) == original.update(ball, [person], cut=cut)
        assert policy.last == original.last


@pytest.mark.parametrize('name', ['unknown', '', 'Temporal', None, [], True])
def test_unknown_profile_fails_before_import_or_creation(name, monkeypatch):
    monkeypatch.setattr(control_profiles, 'import_module', lambda _: pytest.fail('Unexpected import'))
    with pytest.raises(ValueError, match='Unknown control profile'):
        create_control(25, name)


@pytest.mark.parametrize('fps', [0, -1, float('nan'), float('inf'), None, '25', True])
def test_invalid_fps_cannot_receive_metadata(fps):
    with pytest.raises(ValueError, match='fps'):
        control_profile_metadata(fps, 'standard')


def test_temporal_metadata_matches_current_dynamic_profile_and_is_copied():
    from vision.continuity_control import ConfirmedOwnerPossession

    policy = create_control(25, 'temporal')
    metadata = control_profile_metadata(25, 'temporal')
    assert type(policy) is ConfirmedOwnerPossession
    assert metadata['name'] == 'temporal' and metadata['id'] == 'temporal_motion_023'
    assert metadata['parameters'] == ConfirmedOwnerPossession.profile()
    assert metadata['parameters_sha256'] == _sha(metadata['parameters'])
    assert metadata['policy_code_sha256'] == hashlib.sha256(
        Path(inspect.getsourcefile(ConfirmedOwnerPossession)).read_bytes()).hexdigest()
    assert metadata['baseline_code_sha256'] == hashlib.sha256(
        Path(inspect.getsourcefile(Possession)).read_bytes()).hexdigest()
    metadata['parameters']['version'] = 'tampered local copy'
    assert ConfirmedOwnerPossession.profile()['version'] != 'tampered local copy'


@pytest.mark.parametrize('timeline', [{}, {'fps': 25}, {'control_profile': None}])
def test_missing_or_none_profile_keeps_legacy_selection_and_inventory(timeline):
    assert validate_timeline_profile(timeline) == 'standard'
    assert profile_inventory(timeline) == []


@pytest.mark.parametrize('name', ['standard', 'temporal'])
def test_current_metadata_roundtrips_and_inventory_names_exact_dependencies(name):
    timeline = dict(fps=25., control_profile=control_profile_metadata(25., name))
    assert validate_timeline_profile(json.loads(json.dumps(timeline))) == name
    inventory = profile_inventory(timeline)
    assert [entry['role'] for entry in inventory] == (
        ['control_policy'] if name == 'standard' else [
            'control_policy', 'baseline_control_policy', 'control_dependency:temporal_control.py'])
    assert inventory[0]['sha256'] == timeline['control_profile']['policy_code_sha256']
    assert all(Path(entry['path']).is_absolute() and Path(entry['path']).is_file() for entry in inventory)


def test_fps_dependent_standard_settings_cannot_be_reused_at_another_fps():
    metadata = control_profile_metadata(25., 'standard')
    assert metadata['parameters'] == dict(required=3, window=6)
    with pytest.raises(ValueError, match='parameters or code hashes'):
        validate_timeline_profile(dict(fps=60., control_profile=metadata))


@pytest.mark.parametrize('field,value', [
    ('name', 'invented'), ('id', 'wrong-id'), ('parameters', []),
    ('parameters_sha256', '0' * 64), ('policy_code_sha256', '0' * 64),
    ('baseline_code_sha256', '0' * 64),
])
def test_tampered_metadata_fields_are_rejected(field, value):
    metadata = control_profile_metadata(25., 'temporal')
    metadata[field] = value
    with pytest.raises(ValueError):
        validate_timeline_profile(dict(fps=25., control_profile=metadata))


def test_rehashing_modified_parameters_does_not_authorize_a_different_policy():
    metadata = control_profile_metadata(25., 'temporal')
    metadata['parameters']['motion_observations'] = 1
    metadata['parameters_sha256'] = _sha(metadata['parameters'])
    with pytest.raises(ValueError, match='parameters or code hashes'):
        validate_timeline_profile(dict(fps=25., control_profile=metadata))


def test_code_changes_after_timeline_creation_are_rejected(monkeypatch):
    timeline = dict(fps=25., control_profile=control_profile_metadata(25., 'standard'))
    original = control_profiles._file_record
    monkeypatch.setattr(control_profiles, '_file_record',
                        lambda selected: dict(original(selected), sha256='f' * 64))
    with pytest.raises(ValueError, match='parameters or code hashes'):
        validate_timeline_profile(timeline)


@pytest.mark.parametrize('metadata', [False, 'temporal', [], {}, {'name': 'temporal'}])
def test_malformed_metadata_does_not_silently_select_standard(metadata):
    with pytest.raises(ValueError, match='Malformed'):
        validate_timeline_profile(dict(fps=25., control_profile=metadata))


def test_missing_extra_and_nonfinite_metadata_fields_are_rejected():
    metadata = control_profile_metadata(25., 'standard')
    for altered in (dict(metadata, extra='unbound'),
                    {key: value for key, value in metadata.items() if key != 'id'},
                    dict(metadata, parameters={'window': float('nan')})):
        with pytest.raises(ValueError):
            validate_timeline_profile(dict(fps=25., control_profile=altered))


def test_validation_never_mutates_callers_metadata():
    timeline = dict(fps=25., control_profile=control_profile_metadata(25., 'temporal'))
    original = deepcopy(timeline)
    assert validate_timeline_profile(timeline) == 'temporal'
    assert timeline == original


def _select_continuity_for_test(monkeypatch):
    from vision.continuity_control import ConfirmedOwnerPossession

    original = control_profiles._selected
    monkeypatch.setattr(control_profiles, '_selected',
                        lambda name: ConfirmedOwnerPossession if name == 'temporal' else original(name))
    return ConfirmedOwnerPossession


def test_composed_policy_inventory_hashes_continuity_baseline_and_v2_actual_sources(monkeypatch):
    from vision.temporal_control import TemporalPossession

    continuity = _select_continuity_for_test(monkeypatch)
    timeline = dict(fps=25., control_profile=control_profile_metadata(25., 'temporal'))
    inventory = profile_inventory(timeline)
    assert [entry['role'] for entry in inventory] == [
        'control_policy', 'baseline_control_policy', 'control_dependency:temporal_control.py']
    assert [Path(entry['path']) for entry in inventory] == [
        Path(inspect.getsourcefile(selected)).resolve() for selected in (continuity, Possession, TemporalPossession)]
    for entry in inventory:
        assert entry['sha256'] == hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()
    declared = timeline['control_profile']['parameters']['dependency_module_sha256']
    assert declared == {f"vision/{Path(entry['path']).name}": entry['sha256'] for entry in inventory[1:]}


def test_dependency_inventory_deduplicates_selected_and_baseline_paths(monkeypatch):
    from vision.temporal_control import TemporalPossession

    continuity = _select_continuity_for_test(monkeypatch)
    selected, baseline, temporal = [Path(inspect.getsourcefile(cls)).resolve()
                                    for cls in (continuity, Possession, TemporalPossession)]
    monkeypatch.setattr(continuity, 'policy_dependencies',
                        staticmethod(lambda: [temporal, baseline, selected, temporal, baseline, selected]))
    timeline = dict(fps=25., control_profile=control_profile_metadata(25., 'temporal'))
    inventory = profile_inventory(timeline)
    assert [Path(entry['path']) for entry in inventory] == [selected, baseline, temporal]


def test_extra_dependency_order_is_stable_across_declaration_order(tmp_path, monkeypatch):
    continuity = _select_continuity_for_test(monkeypatch)
    first, last = tmp_path / 'a_helper.py', tmp_path / 'z_helper.py'
    first.write_text('# first source\n')
    last.write_text('# last source\n')
    base_dependencies = continuity.policy_dependencies()
    monkeypatch.setattr(continuity, 'policy_dependencies',
                        staticmethod(lambda: [last, *reversed(base_dependencies), first]))
    timeline = dict(fps=25., control_profile=control_profile_metadata(25., 'temporal'))
    original = profile_inventory(timeline)
    monkeypatch.setattr(continuity, 'policy_dependencies',
                        staticmethod(lambda: [first, *base_dependencies, last]))
    assert profile_inventory(timeline) == original
    assert [entry['role'] for entry in original[2:]] == [
        'control_dependency:a_helper.py', 'control_dependency:temporal_control.py',
        'control_dependency:z_helper.py']


def test_rehashed_dependency_parameter_tampering_cannot_authorize_other_code(monkeypatch):
    _select_continuity_for_test(monkeypatch)
    metadata = control_profile_metadata(25., 'temporal')
    metadata['parameters']['dependency_module_sha256']['vision/temporal_control.py'] = '0' * 64
    metadata['parameters_sha256'] = _sha(metadata['parameters'])
    with pytest.raises(ValueError, match='parameters or code hashes'):
        validate_timeline_profile(dict(fps=25., control_profile=metadata))


def test_dependency_source_change_rejects_timeline_even_when_selected_code_is_unchanged(tmp_path, monkeypatch):
    continuity = _select_continuity_for_test(monkeypatch)
    dependency = tmp_path / 'dependency.py'
    dependency.write_text('# original dependency\n')
    original_dependencies = continuity.policy_dependencies()
    monkeypatch.setattr(continuity, 'policy_dependencies',
                        staticmethod(lambda: [*original_dependencies, dependency]))
    metadata = control_profile_metadata(25., 'temporal')
    dependency.write_text('# changed dependency\n')
    current = control_profile_metadata(25., 'temporal')
    assert metadata['policy_code_sha256'] == current['policy_code_sha256']
    assert metadata['baseline_code_sha256'] == current['baseline_code_sha256']
    assert metadata['parameters']['dependency_module_sha256'] != current['parameters']['dependency_module_sha256']
    with pytest.raises(ValueError, match='parameters or code hashes'):
        validate_timeline_profile(dict(fps=25., control_profile=metadata))


@pytest.mark.parametrize('declared', [None, 'possession.py', 7, [None]])
def test_malformed_dependency_lists_fail_closed(declared, monkeypatch):
    continuity = _select_continuity_for_test(monkeypatch)
    # Freeze otherwise valid settings so this exercises the inventory's contract,
    # independently of the composed policy's own dynamic profile hashing.
    settings = continuity.profile()
    monkeypatch.setattr(continuity, 'profile', staticmethod(lambda: deepcopy(settings)))
    monkeypatch.setattr(continuity, 'policy_dependencies', staticmethod(lambda: declared))
    timeline = dict(fps=25., control_profile=control_profile_metadata(25., 'temporal'))
    with pytest.raises(ValueError, match='dependenc'):
        profile_inventory(timeline)


def test_dependency_inventory_rejects_nonfile_paths(tmp_path, monkeypatch):
    continuity = _select_continuity_for_test(monkeypatch)
    settings = continuity.profile()
    monkeypatch.setattr(continuity, 'profile', staticmethod(lambda: deepcopy(settings)))
    monkeypatch.setattr(continuity, 'policy_dependencies', staticmethod(lambda: [tmp_path]))
    timeline = dict(fps=25., control_profile=control_profile_metadata(25., 'temporal'))
    with pytest.raises(ValueError, match='readable source file'):
        profile_inventory(timeline)
