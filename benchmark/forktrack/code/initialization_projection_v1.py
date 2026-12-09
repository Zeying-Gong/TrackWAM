"""Keep initialization on the same floor projection used by actual EVT movement."""
import json
import numpy as np
from consistent_evt_projection import move_with_consistent_projection


def initialize_zero_pose(collector, robot, navmesh, geometry, enabled, expected_xy, phase):
    before=np.asarray(collector._KIN_POS,dtype=float).copy()
    if not enabled:
        collector.kinematic_move_datagen(robot,[0.,0.,0.],navmesh)
        return dict(phase=phase,status='LEGACY_INITIALIZATION_RETAINED',before=before.tolist(),after=np.asarray(collector._KIN_POS,dtype=float).tolist())
    expected=np.asarray(expected_xy,dtype=float)
    if before.shape!=(3,) or expected.shape!=(2,) or not np.isfinite(before).all() or not np.isfinite(expected).all():
        raise ValueError('Finite initialization state and declared XY required')
    ground=before.copy();ground[2]=geometry.ground_z
    if not geometry.path_is_valid(ground,ground):
        raise RuntimeError('Initial robot origin fails unchanged native geometry: '+json.dumps(dict(phase=phase,declared_xy=expected.tolist(),before=before.tolist(),diagnostic=geometry.last_path_diagnostic)))
    move_with_consistent_projection(collector,robot,[0.,0.,0.],navmesh,geometry)
    after=np.asarray(collector._KIN_POS,dtype=float).copy()
    rendered=np.asarray(robot.get_world_pose()[0],dtype=float)
    error=float(np.linalg.norm(rendered[:2]-expected));internal_error=float(np.linalg.norm(after[:2]-expected))
    record=dict(phase=phase,status='CONSISTENT_FLOOR_INITIALIZATION_VERIFIED',declared_xy=expected.tolist(),before=before.tolist(),after=after.tolist(),rendered_position=rendered.tolist(),declared_xy_error_m=error,internal_xy_error_m=internal_error,maximum_existing_endpoint_snap_m=geometry.endpoint_snap,geometry=geometry.configuration(),occupancy_filter_retained=True)
    if not np.isfinite(rendered).all() or error>geometry.endpoint_snap+1e-7 or internal_error>geometry.endpoint_snap+1e-7:
        raise RuntimeError('Initialization moved beyond unchanged endpoint snap: '+json.dumps(record))
    return record
