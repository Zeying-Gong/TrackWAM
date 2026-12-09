"""Explicit user-requested live cm profile; fail closed on real getter mismatch."""
from pathlib import Path
import json,math,os
PROFILE={'agentMinHeight':100,'agentMinRadius':10,'agentMinIslandRadius':500,'agentMaxRadius':50,'agentMaxStepHeight':40,'agentMaxFloorSlope':45}
EXPECTED={'get_agent_min_height':1.0,'get_agent_min_radius':.1,'get_agent_min_island_radius':5.,'get_agent_max_radius':.5,'get_agent_max_step_height':.4,'get_agent_max_slope':45.}
def verify_values(values):
 for key,want in EXPECTED.items():
  if not math.isclose(float(values[key]),want,rel_tol=1e-5,abs_tol=1e-6):raise RuntimeError(f'NavMesh getter mismatch {key}: {values[key]} != {want}')

def install(c,out):
 from omni.anim.navigation.core import NavMeshSettings,acquire_interface
 private=Path(out)/'private';private.mkdir(exist_ok=True)
 original=c.bake_navmesh.__globals__['apply_navmesh_settings']
 def apply(app):
  original(app)
  settings=c.carb.settings.get_settings();base='/exts/omni.anim.navigation.core/navMesh/config/'
  before={k:settings.get(base+k) for k in PROFILE}
  for k,v in PROFILE.items():settings.set(base+k,v)
  # Every episode gets a fresh cache, including sequential episodes in one worker.
  settings.set(NavMeshSettings.CACHE_ENABLED_SETTING_PATH,False)
  nav=acquire_interface();native=Path(nav.get_cache_dir());isolated=Path(out).resolve()/'isolated_native_navmesh_cache';isolated.mkdir(exist_ok=False)
  kit_root=os.environ.get('TRACKWAM_KIT_ROOT')
  valid_cache=str(native).startswith('/isaac-sim/kit/cache/')
  if kit_root:
   valid_cache=valid_cache or native.absolute().is_relative_to(Path(kit_root).resolve()/'cache')
  if not valid_cache:raise RuntimeError('Unexpected native cache path: '+str(native))
  previous_cache=None
  if native.is_symlink():
   previous_cache=native.resolve()
   worker_root=Path(out).resolve().parents[1]
   if previous_cache.parent.parent.parent!=worker_root or previous_cache.name!='isolated_native_navmesh_cache':raise RuntimeError('Unexpected prior cache owner: '+str(previous_cache))
   native.unlink() # only this worker symlink; preserve previous episode cache on NAS
  saved=native.with_name(native.name+'.pre_regression_'+str(os.getpid()))
  if native.exists():native.rename(saved)
  native.parent.mkdir(parents=True,exist_ok=True);native.symlink_to(isolated,target_is_directory=True)
  assert native.resolve()==isolated
  after={k:settings.get(base+k) for k in PROFILE};assert after==PROFILE
  record=dict(previous_episode_cache=str(previous_cache) if previous_cache else None,profile_cm=PROFILE,live_before=before,live_after=after,cache_enabled_setting=NavMeshSettings.CACHE_ENABLED_SETTING_PATH,cache_enabled=settings.get(NavMeshSettings.CACHE_ENABLED_SETTING_PATH),native_cache_path=str(native),isolated_cache=str(isolated),prior_pod_cache_preserved=str(saved),force_rebake=True)
  (private/'navmesh_regression_configuration.json').write_text(json.dumps(record,indent=2));print('NAVMESH_REGRESSION_CONFIGURATION '+json.dumps(record),flush=True)
 c.bake_navmesh.__globals__['apply_navmesh_settings']=apply

def verify(mesh,out):
 values={name:getattr(mesh,name)() for name in EXPECTED}
 record=dict(actual_getters=values,expected_meters=EXPECTED,passed=False)
 p=Path(out)/'private/navmesh_regression_getters.json'
 try:verify_values(values);record['passed']=True
 finally:p.write_text(json.dumps(record,indent=2))
 print('NAVMESH_REGRESSION_GETTERS '+json.dumps(record),flush=True)
