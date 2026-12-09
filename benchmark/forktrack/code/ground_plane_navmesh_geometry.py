"""Use the planner's fixed floor plane for planar carrier NavMesh queries.

The robot render root is elevated above its floor. Its root height must not
select a different nearest NavMesh surface. XY, native radius and all existing
segment/snap thresholds remain unchanged. This adapter is for references whose
navigation plane is explicitly constant, not a multi-floor walking model.
"""
import math
import numpy as np
from oracle_navmesh_geometry import StrictOracleNavmeshGeometry


class GroundPlaneNavmeshGeometry(StrictOracleNavmeshGeometry):
    def __init__(self,*args,ground_z,**kwargs):
        self.ground_z=float(ground_z)
        if not math.isfinite(self.ground_z):
            raise ValueError('A finite source navigation floor is required')
        super().__init__(*args,**kwargs)

    def _project(self,point):
        query=np.asarray(point,dtype=float).copy()
        if query.shape!=(3,) or not np.isfinite(query).all():
            raise ValueError('Expected a finite robot query position')
        query[2]=self.ground_z
        return super()._project(query)

    def configuration(self):
        return dict(**super().configuration(),native_query_ground_z_m=self.ground_z,
                    elevated_robot_root_not_navigation_query_height=True)
