"""Keep an already-supported stationary XY request from accumulating roundoff.

Native projection, occupancy, body height, pose application and every movement
remain upstream. No coordinates are rounded and no authored spawn is changed.
"""
import math
import numpy as np

EPSILON_M=1e-5

def install_zero_carrier_projection(collector):
    if getattr(collector,'_sage_zero_projection_profile',None) is not None:
        raise RuntimeError('Zero-carrier projection profile already installed')
    original_move=collector.kinematic_move_datagen
    state=dict(version=1,enabled=True,maximum_numeric_xy_error_m=EPSILON_M,
               zero_calls=0,preserved_numeric_projections=0,largest_preserved_error_m=0.,
               scope='Exactly zero XY velocity only; retain requested XY within10micrometres of original native projection',
               original_native_projection_and_occupancy_retained=True)
    def move(robot,action,navmesh):
        values=list(map(float,action))
        if len(values)!=3 or not all(math.isfinite(v) for v in values):raise ValueError('Invalid carrier action')
        if values[0]!=0. or values[1]!=0.:return original_move(robot,action,navmesh)
        state['zero_calls']+=1;original_snap=collector.snap_to_navmesh
        def project(mesh,xyz,search_radius=1.):
            if mesh is not navmesh:raise ValueError('Unexpected navigation mesh')
            hit=original_snap(mesh,xyz,search_radius=search_radius)
            if hit is None:return None
            requested=np.asarray(xyz,dtype=float);result=np.asarray(hit,dtype=float)
            if requested.shape!=(3,) or result.shape!=(3,) or not np.isfinite(requested).all() or not np.isfinite(result).all():raise ValueError('Malformed native projection')
            error=float(np.linalg.norm(result[:2]-requested[:2]))
            occupancy=getattr(collector,'_GLOBAL_OCC',None)
            occupancy_safe=(occupancy is None or
                            (collector._occ_is_free(occupancy,result[0],result[1]) and
                             collector._occ_is_free(occupancy,requested[0],requested[1])))
            if error<=EPSILON_M and occupancy_safe:
                result=result.copy();result[:2]=requested[:2]
                state['preserved_numeric_projections']+=1;state['largest_preserved_error_m']=max(state['largest_preserved_error_m'],error)
            return result
        collector.snap_to_navmesh=project
        try:return original_move(robot,action,navmesh)
        finally:collector.snap_to_navmesh=original_snap
    collector.kinematic_move_datagen=move;collector._sage_zero_projection_profile=state
    return state
