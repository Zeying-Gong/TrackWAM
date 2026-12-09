"""Strict native NavMesh geometry for the private occlusion oracle.

Unlike the upstream convenience projection, this bridge never changes a native
API exception into a known unavailable point. It has no scene or target access.
"""
import copy
import math
import numpy as np


def _point(value):
    result=np.asarray(value,dtype=float)
    if result.shape!=(3,) or not np.isfinite(result).all():
        raise ValueError('Strict NavMesh query requires finite xyz coordinates')
    return result


class StrictOracleNavmeshGeometry:
    def __init__(self,navmesh,point_factory,agent_radius,max_navmesh_snap,endpoint_snap_m=.05):
        self.radius=float(agent_radius);self.max_snap=float(max_navmesh_snap)
        self.endpoint_snap=float(endpoint_snap_m)
        if (not all(math.isfinite(value) for value in (self.radius,self.max_snap,self.endpoint_snap))
                or self.radius<=0 or self.max_snap<0 or self.endpoint_snap<=0
                or not callable(point_factory)
                or not callable(getattr(navmesh,'query_closest_point',None))):
            raise ValueError('Strict oracle NavMesh requires native API and valid geometry settings')
        self.navmesh=navmesh;self.point_factory=point_factory
        self.spacing=max(.08,min(.25,self.radius*.5))
        self.interior_snap=max(.04,min(self.max_snap*.35,self.radius*.5))
        self._last_path_diagnostic=None
        self._native_query_calls=0

    @property
    def last_path_diagnostic(self):
        return copy.deepcopy(self._last_path_diagnostic)

    def configuration(self):
        return dict(query_mode='strict_direct_query_closest_point',agent_radius_m=self.radius,
                    max_navmesh_snap_m=self.max_snap,
                    endpoint_snap_m=self.endpoint_snap,sample_spacing_m=self.spacing,
                    interior_snap_limit_m=self.interior_snap,interior_sample_dtype='float32')

    def _project(self,point):
        requested=_point(point)
        # Keep the native Float3 binding at the API edge and allow every API
        # exception to propagate to the selector's geometry-error diagnostic.
        native_point=self.point_factory(requested)
        self._native_query_calls+=1
        returned=self.navmesh.query_closest_point(native_point,agent_radius=self.radius)
        if returned is None:
            return None
        if not isinstance(returned,(list,tuple)) or not returned:
            raise ValueError('Malformed native query_closest_point result')
        if returned[0] is None:
            return None
        return _point(returned[0])

    def path_is_valid(self,start,end):
        diagnostic=dict(version=1,configuration=self.configuration(),start_position_world=None,
                        end_position_world=None,queries=[],valid=None,first_failure=None,error=None)
        self._last_path_diagnostic=diagnostic
        try:
            return self._check_path(start,end,diagnostic)
        except Exception as error:
            diagnostic.update(valid=None,error=type(error).__name__+': '+str(error))
            raise

    def _check_path(self,start,end,diagnostic):
        start,end=_point(start),_point(end)
        diagnostic.update(start_position_world=start.tolist(),end_position_world=end.tolist())

        def check(point,kind,limit,index):
            query=dict(kind=kind,sample_index=index,requested_position_world=np.asarray(point,dtype=float).tolist(),
                       closest_position_world=None,xy_snap_m=None,snap_limit_m=limit,
                       status='error',valid=None,error=None,native_query_calls=0)
            diagnostic['queries'].append(query)
            before=self._native_query_calls
            try:
                projected=self._project(point)
                snap=None if projected is None else float(np.linalg.norm(projected[:2]-point[:2]))
                valid=projected is not None and snap<=limit
                query.update(closest_position_world=None if projected is None else projected.tolist(),
                             xy_snap_m=snap,status='unavailable' if projected is None else 'projected',valid=valid)
                if not valid:
                    diagnostic.update(valid=False,first_failure=len(diagnostic['queries'])-1)
                return valid
            except Exception as error:
                query['error']=type(error).__name__+': '+str(error)
                diagnostic['first_failure']=len(diagnostic['queries'])-1
                raise
            finally:
                query['native_query_calls']=self._native_query_calls-before

        for index,point in enumerate((start,end)):
            if not check(point,'start' if index==0 else 'end',self.endpoint_snap,index):
                return False
        # Match the original native segment sampling and horizontal snap limit.
        first,last=np.asarray(start,dtype=np.float32),np.asarray(end,dtype=np.float32)
        length=float(np.linalg.norm(last[:2]-first[:2]))
        if length<1e-6:
            diagnostic['valid']=True
            return True
        steps=max(2,int(math.ceil(length/self.spacing)))
        for index in range(1,steps):
            sample=first+(last-first)*(float(index)/float(steps))
            if not check(sample,'interior',self.interior_snap,index):
                return False
        diagnostic['valid']=True
        return True
