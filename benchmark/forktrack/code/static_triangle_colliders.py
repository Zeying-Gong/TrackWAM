"""Opt-in static triangle PhysX representation for original scene proxy meshes.

Keeps all mesh vertices/faces and CollisionAPI enabled. Changes PhysX shape
approximation from convex decomposition to the actual static triangles only.
Never applicable to a rigid body or its children. No source asset is written.
"""
import hashlib,json
import numpy as np

def configure(stage):
 from pxr import Usd,UsdGeom,UsdPhysics
 root=stage.GetPrimAtPath('/World/scene_collision')
 if not root.IsValid():raise ValueError('Missing original scene collision root')
 def geometry(mesh):
  data={k:np.asarray(getattr(mesh,f'Get{k}Attr')().Get()).tobytes() for k in ['Points','FaceVertexCounts','FaceVertexIndices']}
  return {k:hashlib.sha256(v).hexdigest() for k,v in data.items()}
 rows=[]
 for prim in Usd.PrimRange(root):
  if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
  node=prim
  while node.IsValid() and not node.IsPseudoRoot():
   if node.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('Triangle override is forbidden on rigid-body descendants: '+str(prim.GetPath()))
   node=node.GetParent()
  mesh=UsdGeom.Mesh(prim);before=geometry(mesh);collision=UsdPhysics.CollisionAPI(prim);enabled=collision.GetCollisionEnabledAttr().Get()
  if enabled is False:raise ValueError('Expected enabled scene collision mesh')
  schema=UsdPhysics.MeshCollisionAPI(prim) if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else UsdPhysics.MeshCollisionAPI.Apply(prim)
  original=schema.GetApproximationAttr().Get();schema.CreateApproximationAttr().Set('none')
  assert schema.GetApproximationAttr().Get()=='none' and geometry(mesh)==before and collision.GetCollisionEnabledAttr().Get()==enabled
  rows.append(dict(path=str(prim.GetPath()),original_approximation=original,new_approximation='none',geometry_sha256=before,collision_enabled=enabled))
 if not rows:raise ValueError('No enabled static meshes found')
 return dict(mode='static_original_triangle_PhysX_representation',meshes=rows,mesh_count=len(rows),source_asset_unchanged=True,vertices_and_faces_unchanged=True,collision_api_enabled_unchanged=True,rigid_bodies_modified=False,physics_collision_approximation_changed=True,boundary='Opt-in physical shape representation change, not a no-collision mode. Native navigation and RTX proxy depth use original geometry; full strict rollout and audits still mandatory.')
