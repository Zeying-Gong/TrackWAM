"""PhysX107.3 raycast_all uses RaycastHit.collision, not a dictionary.

Callbacks never raise into C++: errors are retained and propagated after the
query. An unknown query must not silently become a clear line of sight.
"""
import numpy as np
ADAPTER='physx107_3_object_hit_fail_closed_v1'
def static_blocked(query,float3,eye,point,stats):
 delta=np.asarray(point,dtype=float)-np.asarray(eye,dtype=float);distance=float(np.linalg.norm(delta))
 if not np.isfinite(delta).all() or not np.isfinite(distance):raise ValueError('Unknown finite ray geometry')
 if distance<=.04:return False
 result=dict(blocked=False,error=None);stats['queries']=stats.get('queries',0)+1
 def callback(hit):
  try:
   collider=hit.collision
   if not isinstance(collider,str) or not collider.startswith('/'):raise ValueError('Unknown PhysX collision identity')
   stats['hits']=stats.get('hits',0)+1
   if collider=='/World/scene_collision' or collider.startswith('/World/scene_collision/'):
    result['blocked']=True;stats['static_hits']=stats.get('static_hits',0)+1;return False
   return True
  except Exception as error:
   result['error']=repr(error);stats['errors']=stats.get('errors',0)+1;return False
 query.raycast_all(float3(*map(float,eye)),float3(*map(float,delta/distance)),distance-.04,callback)
 if result['error'] is not None:raise ValueError('PhysX raycast callback failed: '+result['error'])
 return result['blocked']
