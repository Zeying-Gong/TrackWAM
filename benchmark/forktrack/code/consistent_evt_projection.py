"""Scoped native projection using the same radius and snap limit as the guard.

The upstream movement function, occupancy filter, yaw integration and robot
pose application remain intact. Never catches a native query exception.
"""
import numpy as np


def move_with_consistent_projection(collector, robot, action, navmesh, geometry):
    if geometry.navmesh is not navmesh:
        raise ValueError('Movement and guard must share the same native NavMesh')
    original = collector.snap_to_navmesh

    def project(mesh, xyz, search_radius=1.):
        if mesh is not navmesh:
            raise ValueError('Unexpected NavMesh during guarded native movement')
        # search_radius is the upstream helper's misleading argument name.
        # Use the explicitly configured guard radius instead of passing that
        # positional value into the native area_indices parameter.
        point=np.asarray(xyz,dtype=float)
        hit=geometry._project(point)
        if hit is None or float(np.linalg.norm(hit[:2]-point[:2]))>geometry.endpoint_snap:
            return None
        return hit

    collector.snap_to_navmesh=project
    try:
        return collector.kinematic_move_datagen(robot,action,navmesh)
    finally:
        collector.snap_to_navmesh=original
