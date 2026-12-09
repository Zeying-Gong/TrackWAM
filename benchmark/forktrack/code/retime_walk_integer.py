"""Experimental integer-frame walk resampling; original assets stay read-only.

Unlike fractional key-time compression, interpolate the original USD channels
at source time = integer output frame * multiplier. Runtime RGB still must
verify whether this addresses MotionMatching's observed bad bounds.
"""
from pathlib import Path
import hashlib,json,math

def _sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def resample_walk_clips(stage,output_dir,multiplier):
 from pxr import Sdf,Usd
 multiplier=float(multiplier);assert math.isfinite(multiplier) and 1<multiplier<=8
 dest=Path(output_dir)/'private/retimed_walk';dest.mkdir(parents=True,exist_ok=False)
 matchers=[p for p in stage.Traverse() if p.GetTypeName()=='MotionMatching' and p.GetParent().GetName()=='Walk'];assert matchers
 paths=sorted({str(t) for p in matchers for t in p.GetRelationship('inputs:clips').GetTargets()});assert paths
 untouched={str(p.GetPath()):{a.GetName():a.GetTimeSamples() for a in p.GetAttributes()} for p in stage.Traverse() if p.GetTypeName()=='SkelAnimation' and str(p.GetPath()) not in paths}
 metadata=dict(version=2,method='original_USD_interpolation_resampled_to_integer_output_frames',multiplier=multiplier,graph_clip_input='inputs:clips (USD relationship)',stage_edit_layer='session',idle_command_seconds_unchanged=True,non_walk_animation_times_unchanged=True,runtime_speed_verified=False,motion_matching_nodes=[str(p.GetPath()) for p in matchers],clips=[],runtime_render_fix_verified=False)
 for index,path in enumerate(paths):
  prim=stage.GetPrimAtPath(path);assert prim.GetTypeName()=='SkelAnimation';spec=next(sp for sp in prim.GetPrimStack() if sp.payloadList.prependedItems);payloads=spec.payloadList.prependedItems;assert len(payloads)==1;payload=payloads[0];assert payload.layerOffset.offset==0
  source=Path(Sdf.ComputeAssetPathRelativeToLayer(spec.layer,payload.assetPath)).resolve();source_sha=_sha(source);original=Usd.Stage.Open(str(source));assert original
  layer=original.Flatten();channels={}
  def inspect(p):
   times=layer.ListTimeSamplesForPath(p)
   if times:channels[p]=times
  layer.Traverse(Sdf.Path.absoluteRootPath,inspect);assert channels
  first=min(t for ts in channels.values() for t in ts);last=max(t for ts in channels.values() for t in ts);frames=list(range(math.ceil(first/multiplier),math.floor(last/multiplier)+1));assert len(frames)>=2
  for p,times in channels.items():
   attr=original.GetAttributeAtPath(p);assert attr
   for t in times:layer.EraseTimeSample(p,t)
   for frame in frames:
    value=attr.Get(Usd.TimeCode(frame*multiplier));assert value is not None;layer.SetTimeSample(p,float(frame),value)
  layer.startTimeCode=float(frames[0]);layer.endTimeCode=float(frames[-1]);copied=dest/(f'{index:02d}_'+source.name);assert layer.Export(str(copied));reopened=Usd.Stage.Open(str(copied));assert reopened
  for p in channels:
   output=reopened.GetAttributeAtPath(p);original_attr=original.GetAttributeAtPath(p);assert output.GetTimeSamples()==list(map(float,frames))
   for frame in frames:assert output.Get(Usd.TimeCode(frame))==original_attr.Get(Usd.TimeCode(frame*multiplier)),(p,frame)
  with Usd.EditContext(stage,stage.GetSessionLayer()):prim.GetPayloads().SetPayloads([Sdf.Payload(str(copied),payload.primPath,payload.layerOffset)])
  assert _sha(source)==source_sha
  metadata['clips'].append(dict(prim_path=path,source=str(source),source_sha256=source_sha,copied_asset=str(copied),copied_sha256=_sha(copied),source_time_codes_per_second=original.GetTimeCodesPerSecond(),source_time_range=[first,last],integer_output_time_range=[frames[0],frames[-1]],integer_frame_count=len(frames),channels=len(channels),interpolation_value_checks=len(frames)*len(channels),end_time_rounding_source_frames=last-frames[-1]*multiplier,all_output_keys_integer=True))
 for path,attrs in untouched.items():
  prim=stage.GetPrimAtPath(path);assert all(prim.GetAttribute(n).GetTimeSamples()==times for n,times in attrs.items())
 metadata['clip_count']=len(metadata['clips']);(dest/'retime_manifest.json').write_text(json.dumps(metadata,indent=2));return metadata

def create_integer_retimed_biped(source_biped,output_dir,multiplier):
 from retime_walk import create_retimed_biped
 return create_retimed_biped(source_biped,output_dir,multiplier,clip_retimer=resample_walk_clips)
