"""Retain a complete, finite native NPC snapshot for the private hold fallback."""
import math
import numpy as np


def stationary_hold_snapshot(expected_paths,obstacles,current_xy,*,world_time,horizon,clearance_margin):
    if (not isinstance(expected_paths,(list,tuple))
            or any(not isinstance(p,str) or not p.startswith('/') for p in expected_paths)
            or len(set(expected_paths))!=len(expected_paths)):
        raise ValueError('Expected stationary NPC identities are unavailable')
    current=np.asarray(current_xy,dtype=float)
    if (current.shape!=(2,) or not np.isfinite(current).all()
            or any(not math.isfinite(float(x)) for x in (world_time,horizon,clearance_margin))
            or horizon<=0 or clearance_margin<0):
        raise ValueError('Invalid stationary NPC prediction inputs')
    retained=[];paths=[]
    for obstacle in obstacles:
        path=obstacle.get('path');position=np.asarray(obstacle.get('pos'),dtype=float)
        velocity=np.asarray(obstacle.get('vel'),dtype=float);radius=obstacle.get('radius')
        if (not isinstance(path,str) or not path.startswith('/')
                or position.shape!=(2,) or velocity.shape!=(2,)
                or not np.isfinite(position).all() or not np.isfinite(velocity).all()
                or isinstance(radius,bool) or not isinstance(radius,(int,float,np.number))
                or not math.isfinite(float(radius)) or radius<0):
            raise ValueError('Stationary NPC snapshot contains an unknown actor state')
        paths.append(path)
        retained.append(dict(path=path,position_xy=position.tolist(),
            estimated_velocity_xy_mps=velocity.tolist(),combined_radius_m=float(radius)))
    if len(set(paths))!=len(paths) or sorted(paths)!=sorted(expected_paths):
        raise ValueError('Stationary NPC snapshot is incomplete or has ambiguous identities')
    return dict(source='complete_native_dynamic_obstacle_estimates',snapshot_complete=True,
        expected_npc_paths=sorted(expected_paths),obstacles=retained,
        current_position_xy=current.tolist(),snapshot_world_time=float(world_time),
        horizon_seconds=float(horizon),clearance_margin_setting_m=float(clearance_margin))
