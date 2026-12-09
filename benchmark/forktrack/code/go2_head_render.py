"""Persistently hide Go2's fused front-head visual faces in every camera.

The pinned model has one base visual mesh; Head_upper/lower are guide-purpose
collision shapes. USD holeIndices removes only front visual faces at runtime.
No source asset, point array, material, collider, camera, or body pose is edited.
"""
import hashlib
import numpy as np

def hide_go2_head(stage,robot_path):
 from pxr import UsdGeom,UsdPhysics,Vt
 path=str(robot_path)+'/base/visuals/mesh_0';prim=stage.GetPrimAtPath(path)
 if not prim.IsValid() or not prim.IsA(UsdGeom.Mesh) or prim.IsInstanceProxy():
  raise RuntimeError('Expected editable pinned Go2 base visual mesh')
 if prim.HasAPI(UsdPhysics.CollisionAPI):raise RuntimeError('Head hiding must not edit a collision mesh')
 mesh=UsdGeom.Mesh(prim);points=np.asarray(mesh.GetPointsAttr().Get(),dtype=np.float32);counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype=np.int32);indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=np.int32)
 if len(points)!=233784 or len(counts)!=77928 or not np.all(counts==3):
  raise RuntimeError('Unreviewed Go2 visual topology; head-face selector needs verification')
 head=np.flatnonzero(points[indices.reshape(-1,3),0].max(axis=1)>=.215)
 if len(head)!=42651:raise RuntimeError('Pinned Go2 front-head face selection differs')
 original=list(mesh.GetHoleIndicesAttr().Get() or []);hidden=sorted(set(original)|set(map(int,head)))
 mesh.CreateHoleIndicesAttr().Set(Vt.IntArray(hidden))
 if list(mesh.GetHoleIndicesAttr().Get())!=hidden:raise RuntimeError('Persistent head-face visibility readback failed')
 return dict(mode='persistent_front_head_visual_face_holes_all_views',mesh_path=path,hidden_face_count=len(head),mesh_face_count=len(counts),mesh_point_count=len(points),head_face_selector='any triangle vertex mesh-local x >=0.215m',hidden_indices_sha256=hashlib.sha256(np.asarray(hidden,dtype=np.int32).tobytes()).hexdigest(),points_sha256=hashlib.sha256(points.tobytes()).hexdigest(),original_hole_indices=original,all_camera_views=True,camera_pose_unchanged=True,collision_geometry_unchanged=True,source_asset_unchanged=True,per_view_visibility_switching=False)
