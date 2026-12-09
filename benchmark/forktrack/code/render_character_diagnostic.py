"""Read-only USD hierarchy/bounds when a rendered target disappears.

These are USD bounds, not a certificate of the renderer's GPU skinning state.
No transform, visibility, timeline, animation or sensor state is written.
"""
import json,math
from pathlib import Path

def record(stage,path,step,timeline_seconds,output):
 from pxr import Usd,UsdGeom
 report=dict(step=step,path=path,timeline_seconds=float(timeline_seconds),kind='READ_ONLY_USD_BOUND_DIAGNOSTIC_NOT_GPU_RENDER_CERTIFICATE')
 try:
  tc=float(timeline_seconds)*float(stage.GetTimeCodesPerSecond());time=Usd.TimeCode(tc)
  report['timecode']=tc;report['stage_tcps']=float(stage.GetTimeCodesPerSecond())
  cache=UsdGeom.BBoxCache(time,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy],useExtentsHint=False,ignoreVisibility=False)
  rows=[]
  for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
   if not prim.IsA(UsdGeom.Xformable):continue
   xf=UsdGeom.Xformable(prim);m=xf.ComputeLocalToWorldTransform(time)
   item=dict(path=str(prim.GetPath()),type=prim.GetTypeName(),reset_xform_stack=xf.GetResetXformStack(),world_matrix=[[float(m[i][j]) for j in range(4)] for i in range(4)])
   if prim.IsA(UsdGeom.Imageable):item['computed_visibility']=str(UsdGeom.Imageable(prim).ComputeVisibility(time))
   if prim.IsA(UsdGeom.Boundable):
    attr=UsdGeom.Boundable(prim).GetExtentAttr();value=attr.Get(time);item['authored_extent']=None if value is None else [[float(x) for x in v] for v in value]
   if prim.IsA(UsdGeom.Mesh) or prim.GetTypeName()=='SkelRoot':
    bounds=cache.ComputeWorldBound(prim).ComputeAlignedRange();item['usd_world_bound']=dict(empty=bounds.IsEmpty(),minimum=list(map(float,bounds.GetMin())),maximum=list(map(float,bounds.GetMax())))
   rows.append(item)
  report.update(status='USD_READBACK_RECORDED',prims=rows)
  # Independent public AG world-joint readbacks help distinguish a malformed
  # computed USD bound from actual bone positions. Missing joints stay unknown.
  import omni.anim.graph.core as ag
  import carb
  bones=[]
  for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
   if prim.GetTypeName()!='SkelRoot':continue
   character=ag.get_character(str(prim.GetPath()))
   if character is None:continue
   names=[]
   for child in Usd.PrimRange(prim):
    if child.GetTypeName()=='Skeleton':
     values=child.GetAttribute('joints').Get() or []
     names=[str(x).split('/')[-1] for x in values]
     break
   selected=list(dict.fromkeys(names[:2]+[n for n in names if any(k in n.lower() for k in ('head','pelvis','foot','hips'))]))[:10]
   for name in selected:
    pos=carb.Float3(float('nan'),float('nan'),float('nan'));rot=carb.Float4(float('nan'),float('nan'),float('nan'),float('nan'))
    returned=character.get_joint_transform(name,pos,rot);p=[float(pos[i]) for i in range(3)];q=[float(rot[i]) for i in range(4)];valid=all(math.isfinite(x) for x in p+q)
    bones.append(dict(skel_path=str(prim.GetPath()),joint_name=name,api_return=repr(returned),finite=valid,world_position=p if valid else None,world_rotation=q if valid else None))
  report['ag_world_joint_readbacks']=bones
 except Exception as error:report.update(status='USD_DIAGNOSTIC_READ_FAILED',error=repr(error))
 with Path(output).open('a') as f:f.write(json.dumps(report,allow_nan=False)+'\n')
