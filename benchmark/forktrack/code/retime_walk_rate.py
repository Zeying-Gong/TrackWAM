"""Experimental clip-rate metadata retiming, preserving every native key/value.

Only private Walk payload metadata changes. Integer source-frame indices and
all sampled poses stay intact; USD composition performs the time conversion.
"""
from pathlib import Path
import hashlib,json,math

def _sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def retime_clip_rates(stage,output_dir,multiplier):
 from pxr import Sdf,Usd
 multiplier=float(multiplier);assert math.isfinite(multiplier) and 1<multiplier<=8
 dest=Path(output_dir)/'private/retimed_walk';dest.mkdir(parents=True,exist_ok=False)
 matchers=[p for p in stage.Traverse() if p.GetTypeName()=='MotionMatching' and p.GetParent().GetName()=='Walk'];assert matchers
 paths=sorted({str(t) for p in matchers for t in p.GetRelationship('inputs:clips').GetTargets()});assert paths
 untouched={str(p.GetPath()):{a.GetName():a.GetTimeSamples() for a in p.GetAttributes()} for p in stage.Traverse() if p.GetTypeName()=='SkelAnimation' and str(p.GetPath()) not in paths}
 metadata=dict(version=3,method='preserve_source_frame_indices_and_pose_values_scale_clip_rate_metadata',multiplier=multiplier,graph_clip_input='inputs:clips (USD relationship)',stage_edit_layer='session',idle_command_seconds_unchanged=True,non_walk_animation_times_unchanged=True,runtime_speed_verified=False,runtime_render_fix_verified=False,motion_matching_nodes=[str(p.GetPath()) for p in matchers],clips=[])
 for index,path in enumerate(paths):
  prim=stage.GetPrimAtPath(path);assert prim.GetTypeName()=='SkelAnimation';spec=next(sp for sp in prim.GetPrimStack() if sp.payloadList.prependedItems);payloads=spec.payloadList.prependedItems;assert len(payloads)==1;payload=payloads[0];assert payload.layerOffset.offset==0
  before={a.GetName():a.GetTimeSamples() for a in prim.GetAttributes()};source=Path(Sdf.ComputeAssetPathRelativeToLayer(spec.layer,payload.assetPath)).resolve();source_sha=_sha(source);original=Usd.Stage.Open(str(source));assert original;layer=original.Flatten();channels={}
  def inspect(p):
   times=layer.ListTimeSamplesForPath(p)
   if times:channels[p]=[(t,layer.QueryTimeSample(p,t)) for t in times]
  layer.Traverse(Sdf.Path.absoluteRootPath,inspect);assert channels
  old_tcps=original.GetTimeCodesPerSecond();old_fps=original.GetFramesPerSecond();layer.timeCodesPerSecond=old_tcps*multiplier;layer.framesPerSecond=old_fps*multiplier
  copied=dest/(f'{index:02d}_'+source.name);assert layer.Export(str(copied));reopened=Usd.Stage.Open(str(copied));assert reopened
  for p,records in channels.items():
   a=reopened.GetAttributeAtPath(p);assert a.GetTimeSamples()==[t for t,_ in records]
   for t,value in records:assert a.Get(Usd.TimeCode(t))==value,(p,t)
  with Usd.EditContext(stage,stage.GetSessionLayer()):prim.GetPayloads().SetPayloads([Sdf.Payload(str(copied),payload.primPath,payload.layerOffset)])
  for name,times in before.items():
   expected=[t/multiplier for t in times];actual=prim.GetAttribute(name).GetTimeSamples();assert len(actual)==len(expected) and all(abs(a-b)<1e-7 for a,b in zip(actual,expected)),(path,name)
  assert _sha(source)==source_sha
  metadata['clips'].append(dict(prim_path=path,source=str(source),source_sha256=source_sha,copied_asset=str(copied),copied_sha256=_sha(copied),source_time_codes_per_second=old_tcps,private_time_codes_per_second=reopened.GetTimeCodesPerSecond(),source_frames_per_second=old_fps,private_frames_per_second=reopened.GetFramesPerSecond(),source_keys_and_values_unchanged=True,time_sample_value_checks=sum(len(v) for v in channels.values()),source_key_range=[min(t for v in channels.values() for t,_ in v),max(t for v in channels.values() for t,_ in v)]))
 for path,attrs in untouched.items():
  prim=stage.GetPrimAtPath(path);assert all(prim.GetAttribute(n).GetTimeSamples()==times for n,times in attrs.items())
 metadata['clip_count']=len(metadata['clips']);(dest/'retime_manifest.json').write_text(json.dumps(metadata,indent=2));return metadata

def create_clip_rate_retimed_biped(source_biped,output_dir,multiplier):
 from retime_walk import create_retimed_biped
 return create_retimed_biped(source_biped,output_dir,multiplier,clip_retimer=retime_clip_rates)
