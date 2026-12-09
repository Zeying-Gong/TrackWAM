"""Read-only NavMesh observations; never supply results to a controller gate."""
import datetime
import json
import math
from pathlib import Path
import time


# Exact target/NPC points from the preserved TFbf91N8 failing observation.
FIXED_POINTS={
    'TF_target_initial':[1.4250218869591125,1.1861655710956713,7.413334390804494e-10],
    'TF_npc_initial':[-0.8696992992934666,5.912468433659299,7.691018932831639e-10],
}
MESH_GETTERS=('get_mesh_signature','get_agent_min_height','get_agent_min_radius',
    'get_agent_max_radius','get_agent_max_step_height','get_agent_max_slope',
    'get_agent_min_island_radius','get_agent_sampling_distance','get_area_count')
NAV_GETTERS=('is_navmesh_baking','get_cache_dir')
CONFIG_ROOT='/persistent/exts/omni.anim.navigation.core/navMesh/config'
SETTING_PATHS=(CONFIG_ROOT,)+tuple(CONFIG_ROOT+'/'+key for key in (
    'agentMinRadius','agentMaxRadius','agentMinHeight','agentMaxHeight',
    'agentMaxStepHeight','agentMaxSlope','agentMinIslandRadius','agentSamplingDistance',
    'cellSize','cellHeight','regionMergeSize','autoRebakeOnChanges'))
# Persistent preferences need not equal the currently opened stage's values.
# Read both namespaces; these observations never set settings or affect guards.
LIVE_CONFIG_ROOT='/exts/omni.anim.navigation.core/navMesh/config'
SETTING_PATHS+=tuple(path.replace('/persistent','',1) for path in SETTING_PATHS)
SETTING_PATHS+=(
    CONFIG_ROOT+'/autoRebakeDelaySeconds',
    LIVE_CONFIG_ROOT+'/autoRebakeDelaySeconds',
    '/persistent/exts/omni.anim.navigation.core/navMesh/useGpu',
    '/exts/omni.anim.navigation.core/navMesh/useGpu',
)


def error_record(error):
    return dict(type=type(error).__name__,message=str(error))


def encode(value):
    """Keep complete small query results without assuming a native return type."""
    if value is None or isinstance(value,(str,bool,int)):return value
    if isinstance(value,float):
        return value if math.isfinite(value) else dict(nonfinite_repr=repr(value))
    if isinstance(value,bytes):return dict(bytes_hex=value.hex())
    if isinstance(value,dict):return {str(k):encode(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [encode(v) for v in value]
    try:
        size=len(value)
        return [encode(value[i]) for i in range(size)]
    except (TypeError,AttributeError):
        return dict(native_type=type(value).__module__+'.'+type(value).__qualname__,repr=repr(value))


def read_optional(obj,name):
    try:
        method=getattr(obj,name,None)
        if not callable(method):return dict(available=False,value=None,error=None)
        return dict(available=True,value=encode(method()),error=None)
    except Exception as error:
        return dict(available=True,value=None,error=error_record(error))


class NavMeshIdentityDiagnostic:
    def __init__(self,output,cached_mesh,nav,settings,point_factory,clock_reader,actor_reader,load_reader):
        self.output=Path(output);self.cached_mesh=cached_mesh;self.nav=nav;self.settings=settings
        self.point_factory=point_factory;self.clock_reader=clock_reader
        self.actor_reader=actor_reader;self.load_reader=load_reader;self.sequence=0

    def _clock(self):
        value=dict(monotonic_seconds=time.monotonic(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        try:value.update(encode(self.clock_reader()))
        except Exception as error:value['read_error']=error_record(error)
        return value

    def _mesh(self,mesh,points):
        result=dict(available=mesh is not None,
            wrapper_type=type(mesh).__module__+'.'+type(mesh).__qualname__,
            wrapper_python_id=id(mesh),wrapper_repr=repr(mesh),
            wrapper_identity_boundary='Python wrapper identity is not proof of baked-mesh identity',
            getters={name:read_optional(mesh,name) for name in MESH_GETTERS},queries=[])
        if mesh is None:return result
        for label,point in points.items():
            for repeat in range(3):
                query=dict(point_label=label,requested_position_world=encode(point),
                    repeat_index=repeat,agent_radius_m=.25,started=self._clock(),
                    returned_type=None,returned_repr=None,returned_serialized=None,
                    closest_position_world=None,island_id=None,error=None)
                try:
                    native_point=self.point_factory(point)
                    query['native_requested_point']=encode(native_point)
                    returned=mesh.query_closest_point(native_point,agent_radius=.25)
                    query.update(returned_type=type(returned).__module__+'.'+type(returned).__qualname__,
                        returned_repr=repr(returned),returned_serialized=encode(returned))
                    # The known signature returns (Float3 or None, island_id).
                    # Other shapes remain fully recorded; never retry an overload.
                    if isinstance(returned,(tuple,list)) and len(returned)==2:
                        query['closest_position_world']=encode(returned[0])
                        query['island_id']=encode(returned[1])
                except Exception as error:query['error']=error_record(error)
                query['finished']=self._clock();result['queries'].append(query)
        return result

    def sample(self,label,actor_positions=None):
        """All probe errors are evidence; none changes original control decisions."""
        self.sequence+=1
        record=dict(sequence=self.sequence,label=label,started=self._clock(),
            read_only_diagnostic=True,original_guard_unchanged=True,
            controller_consumes_probe_results=False,query_repeats=3,
            query_selection_policy='retain_every_return_no_passing_result_selection',errors={})
        try:
            if actor_positions is None:
                try:actor_positions=self.actor_reader()
                except Exception as error:
                    actor_positions={};record['errors']['actor_reader']=error_record(error)
            record['actor_readback']=encode(actor_positions)
            points=dict(FIXED_POINTS)
            for actor,value in actor_positions.items():
                if isinstance(value,dict) and 'error' in value:
                    record['errors']['actor:'+actor]=value['error'];continue
                try:points['current:'+actor]=[float(value[i]) for i in range(3)]
                except Exception as error:record['errors']['actor:'+actor]=error_record(error)
            record['points']=encode(points)
            record['navigation_getters']={name:read_optional(self.nav,name) for name in NAV_GETTERS}
            record['bake_settings']={}
            for path in SETTING_PATHS:
                try:record['bake_settings'][path]=dict(value=encode(self.settings.get(path)),error=None)
                except Exception as error:record['bake_settings'][path]=dict(value=None,error=error_record(error))
            try:record['stage_load_state']=encode(self.load_reader())
            except Exception as error:record['errors']['stage_load_state']=error_record(error)
            live=None
            try:live=self.nav.get_navmesh()
            except Exception as error:record['errors']['live_get_navmesh']=error_record(error)
            record['cached_and_live_same_python_wrapper']=live is self.cached_mesh
            record['cached_mesh']=self._mesh(self.cached_mesh,points)
            record['live_mesh']=self._mesh(live,points)
        except Exception as error:
            record['errors']['probe']=error_record(error)
        record['finished']=self._clock()
        try:
            with self.output.open('a') as stream:
                stream.write(json.dumps(record,allow_nan=False)+'\n')
        except Exception as error:
            # Diagnostics cannot replace a preexisting guard outcome even on IO failure.
            print('NAVMESH_IDENTITY_DIAGNOSTIC_WRITE_ERROR '+json.dumps(dict(
                label=label,error=error_record(error))),flush=True)
        return None
