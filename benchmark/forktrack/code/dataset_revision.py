"""Derived episode edits, preserving the original source and identifiers."""
import copy, hashlib, json, random

def revise_episode(ep, source_sha256, mode, idle_min=.5, idle_max=1.5):
    if mode not in ('cooperative','record_only'):
        raise ValueError('Unsupported candidate pedestrian mode')
    revised=copy.deepcopy(ep)
    rng=random.Random(int(ep.get('seed',0))+20261014)
    changes=[]
    for name in sorted(revised['characters']['commands']):
        for index,command in enumerate(revised['characters']['commands'][name]):
            if command['cmd']=='Idle':
                before=float(command['params'][0]);after=round(rng.uniform(idle_min,idle_max),2)
                command['params'][0]=f'{after:.2f}'
                changes.append(dict(character=name,command_index=index,before_s=before,after_s=after))
    # A separate stream preserves the previously reviewed Idle durations.
    look_rng=random.Random(int(ep.get('seed',0))+20261015)
    look_changes=[]
    for name in sorted(revised['characters']['commands']):
        for index,command in enumerate(revised['characters']['commands'][name]):
            if command['cmd']=='LookAround':
                before=float(command['params'][0]);after=round(look_rng.uniform(idle_min,idle_max),2)
                command['params'][0]=f'{after:.2f}'
                look_changes.append(dict(character=name,command_index=index,before_s=before,after_s=after))
    metadata=dict(version='candidate-20261014-stationary-v2',candidate_mode=mode,
        original_source_sha256=source_sha256,idle_range_s=[idle_min,idle_max],idle_edits=changes,
        lookaround_edits=look_changes,stationary_command_types=['Idle','LookAround'],
        stationary_range_s=[idle_min,idle_max],
        stationary_edits=[dict(edit,command='Idle') for edit in changes]+[dict(edit,command='LookAround') for edit in look_changes],
        requested_moving_speed_mps=[2.,3.],status='candidate_pending_user_visual_confirmation')
    # Behaviour differs only at runtime; both candidates share the same edited commands.
    metadata['effective_episode_sha256']=hashlib.sha256(json.dumps(revised,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return revised,metadata
