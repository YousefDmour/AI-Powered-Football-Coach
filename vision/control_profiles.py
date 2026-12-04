"""Select opt-in control policies and verify their serialized code/configuration.

Legacy timelines without profile metadata select the original Possession class.
Metadata binds the effective settings and both the selected and baseline code;
it never makes a claim about control accuracy.
"""
from copy import deepcopy
import hashlib
from importlib import import_module
import inspect
import json
import math
from pathlib import Path

from vision.possession import Possession


_IDS = {'standard': 'causal_visible_foot_control', 'temporal': 'temporal_motion_023',
        'guarded': 'guarded_reacquisition025'}
_FIELDS = {'name', 'id', 'parameters', 'parameters_sha256', 'policy_code_sha256', 'baseline_code_sha256'}


def _selected(name):
    if not isinstance(name, str) or name not in _IDS:
        raise ValueError(f'Unknown control profile: {name!r}')
    if name == 'standard':
        return Possession
    # Standard inference does not import or initialize the experimental policy.
    if name == 'temporal':
        return import_module('vision.continuity_control').ConfirmedOwnerPossession
    return import_module('vision.reacquisition_control').ReacquisitionControl


def _valid_fps(fps):
    try:
        valid = not isinstance(fps, bool) and math.isfinite(fps) and fps > 0
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError('Control profile fps must be finite and positive')


def _path_record(filename):
    try:
        path = Path(filename).resolve(strict=True)
        with path.open('rb') as stream:
            sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    except (TypeError, ValueError, OSError) as error:
        raise ValueError('Control policy dependency must be a readable source file') from error
    return dict(path=str(path), sha256=sha256)


def _file_record(selected):
    filename = inspect.getsourcefile(selected)
    if filename is None:
        raise ValueError('Control policy needs an inspectable source file')
    return _path_record(filename)


def _dependency_records(selected):
    declared = getattr(selected, 'policy_dependencies', None)
    if declared is None:
        return []
    if not callable(declared):
        raise ValueError('Control policy dependencies must be provided by a callable')
    dependencies = declared()
    if isinstance(dependencies, (str, bytes, Path)):
        raise ValueError('Control policy dependencies must be an iterable of source paths')
    try:
        records = [_path_record(path) for path in dependencies]
    except TypeError as error:
        raise ValueError('Control policy dependencies must be an iterable of source paths') from error
    return sorted(records, key=lambda row: (Path(row['path']).name.casefold(), row['path'].casefold()))


def _parameter_sha256(parameters):
    payload = json.dumps(parameters, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def create_control(fps, name='standard'):
    """Return a fresh controller; name validation precedes any policy creation."""
    selected = _selected(name)
    _valid_fps(fps)
    return selected(fps)


def control_profile_metadata(fps, name):
    """Describe the current effective profile with hashes matching experiment 023."""
    controller = create_control(fps, name)
    profile = getattr(controller, 'profile', None)
    parameters = (profile() if callable(profile)
                  else {key: getattr(controller, key) for key in ('required', 'window')})
    if not isinstance(parameters, dict):
        raise ValueError('Control profile parameters must be an object')
    parameters = deepcopy(parameters)
    return dict(name=name, id=_IDS[name], parameters=parameters,
                parameters_sha256=_parameter_sha256(parameters),
                policy_code_sha256=_file_record(type(controller))['sha256'],
                baseline_code_sha256=_file_record(Possession)['sha256'])


def validate_timeline_profile(timeline):
    """Return the selected name, rejecting malformed or stale profile metadata."""
    if not isinstance(timeline, dict):
        raise ValueError('Control timeline must be an object')
    metadata = timeline.get('control_profile')
    if metadata is None:
        return 'standard'
    if not isinstance(metadata, dict) or set(metadata) != _FIELDS:
        raise ValueError('Malformed control profile metadata')
    name = metadata.get('name')
    _selected(name)
    if not isinstance(metadata.get('parameters'), dict):
        raise ValueError('Malformed control profile parameters')
    try:
        actual_parameters_hash = _parameter_sha256(metadata['parameters'])
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Malformed control profile parameters') from error
    if actual_parameters_hash != metadata.get('parameters_sha256'):
        raise ValueError('Control profile parameter hash mismatch')
    expected = control_profile_metadata(timeline.get('fps'), name)
    if metadata != expected:
        raise ValueError('Control profile parameters or code hashes differ from the current policy')
    return name


def profile_inventory(timeline):
    """Return selected policy dependencies, leaving legacy audit inventories intact."""
    name = validate_timeline_profile(timeline)
    if timeline.get('control_profile') is None:
        return []
    selected = _selected(name)
    dependencies = _dependency_records(selected)
    candidates = [dict(role='control_policy', **_file_record(selected)),
                  dict(role='baseline_control_policy', **_file_record(Possession))]
    candidates.extend(dict(role=f"control_dependency:{Path(row['path']).name}", **row)
                      for row in dependencies)
    result = []
    seen = set()
    for record in candidates:
        path = Path(record['path'])
        if path not in seen:
            result.append(record)
            seen.add(path)
    return result
