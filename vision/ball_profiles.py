"""Portable, local-only ball profiles with checkpoint integrity validation."""
import hashlib
import json
from pathlib import Path
from project_paths import PROJECT_ROOT

KNOWN_MODELS=dict(primary='c923fb0fa6a21afdc60c878af34302d7eecba17c1c85d5fe437b26d3b7e5e47a',fusion='9d93ca3c4491eb252f1deed8d28ee23c98d1ada08f7c9b0f0e601aca51208f60',auxiliary='8efd03d1dcce5772d578b94ea0ac3e9c1227abb4e11ec9c74324c32bc7ece4c5',classifier='596f91b3ff6c24893a2dbabff90a15fb7fd22ff0aaf8a0f2be2037c33a3b2c1d')


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def load_enhanced(root=PROJECT_ROOT):
    root=Path(root).resolve()
    profile_file=root/'config/ball_enhanced_019.json'
    profile=json.loads(profile_file.read_text(encoding='utf-8'))
    if profile.get('schema')!='football_ball_profile_v1' or profile.get('name')!='enhanced':raise ValueError('Unknown ball profile')
    if (profile.get('imgsz'),profile.get('fusion_policy'),profile.get('edge_guard'),profile.get('recover_closeups'))!=(960,'demand',True,True):raise ValueError('Unsupported profile settings')
    paths={}
    for role in ('primary','fusion','auxiliary','classifier'):
        record=profile[role];path=(root/record['path']).resolve()
        if record['sha256']!=KNOWN_MODELS[role]:raise ValueError(f'{role} checkpoint was not validated for this profile')
        if not path.is_relative_to(root) or not path.is_file():raise ValueError(f'Missing local {role} checkpoint')
        if digest(path)!=record['sha256']:raise ValueError(f'{role} checkpoint hash mismatch')
        paths[role]=path
    patch_file=(root/profile['patch_config']).resolve()
    if not patch_file.is_relative_to(root):raise ValueError('Patch configuration escapes project')
    patch=json.loads(patch_file.read_text(encoding='utf-8'))
    checkpoint=Path(patch['checkpoint'])
    if not checkpoint.is_absolute():checkpoint=patch_file.parent/checkpoint
    if (patch.get('schema')!='ball_patch_recovery_018' or checkpoint.resolve()!=paths['classifier']
        or patch.get('primary_sha256')!=profile['primary']['sha256'] or patch.get('fusion_sha256')!=profile['fusion']['sha256']
        or patch.get('checkpoint_sha256')!=profile['classifier']['sha256'] or patch.get('appearance_threshold')!=0.9907416701316833):raise ValueError('Patch profile binding mismatch')
    return dict(paths,patch_config=patch_file,profile_file=profile_file)
