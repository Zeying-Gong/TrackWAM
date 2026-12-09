"""Same-tick visible geometry selects native follow-distance semantics.

The pinned native method keeps its pose reads, Euclidean diagnostics, actions,
avoidance and projection. Only state selection sees a verified detour distance.
"""
import ast
import copy
import hashlib
import inspect
from pathlib import Path
import textwrap
import numpy as np

NATIVE_SOURCE_SHA256='9aef78248b5643ad8856a2489630b478fd2d08930ee751cbbe3e1e997cd3aab8'
NATIVE_METHOD_SHA256='29b86f4f7085d5eb7a6fea42b2ff1ceded3db3ea345fd2d98b50ca583f1672f3'
VISIBLE_DETOUR_CONTROL=dict(version=1,
    policy='same_visible_tick_strict_direct_before_native_follow_state',
    direct_valid='original_euclidean_retreat_and_hysteresis',
    blocked_valid_path='verified_path_follow_distance_no_euclidean_retreat',
    blocked_path_standoff='strict_stationary_hold_at_existing_route_stop_distance',
    known_unavailable='strict_stationary_hold_no_new_terminal',
    unknown_geometry='technical_failure',hidden_target='unchanged_no_access',
    native_source_sha256=NATIVE_SOURCE_SHA256,native_method_sha256=NATIVE_METHOD_SHA256)
_CACHE={}


def transformed_native_tree(source):
    tree=ast.parse(source)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
        raise RuntimeError('Pinned native update structure differs')
    function=tree.body[0];body=function.body
    def named_assignment(node,name):
        return isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id==name
    starts=[i for i,n in enumerate(body) if named_assignment(n,'body_cmd')]
    ends=[i for i,n in enumerate(body) if named_assignment(n,'turning_without_progress')]
    if len(starts)!=1 or len(ends)!=1 or starts[0]>=ends[0]:
        raise RuntimeError('Pinned native follow-state block differs')
    start,end=starts[0],ends[0];original=body[start:end]
    if not any(isinstance(n,ast.Assign) and named_assignment(n,'close_target_should_retreat') for n in original):
        raise RuntimeError('Pinned native retreat block missing')
    before=ast.parse('if not self._benchmark_begin_visible_detour(follower_pos, target_pos, follower_yaw, delta_time):\n    return').body
    branch=ast.parse('if self._benchmark_visible_detour_record["mode"] == "direct_original":\n    pass\nelse:\n    body_cmd, next_waypoint, tracking_distance = self._benchmark_detour_native_command()\n    too_close_active = False\n    force_nav_for_detour = True').body[0]
    branch.body=original
    body[start:end]=[*before,branch]
    ast.fix_missing_locations(tree)
    return tree,dict(precheck=1,original_state_block_preserved=1,verified_detour_state_branch=1)


def build_visible_update(native_method):
    if native_method in _CACHE:return _CACHE[native_method]
    source_path=Path(inspect.getsourcefile(native_method));source=textwrap.dedent(inspect.getsource(native_method))
    if (hashlib.sha256(source_path.read_bytes()).hexdigest()!=NATIVE_SOURCE_SHA256
            or hashlib.sha256(source.encode()).hexdigest()!=NATIVE_METHOD_SHA256):
        raise RuntimeError('Native visible update identity changed')
    tree,counts=transformed_native_tree(source);namespace=dict(native_method.__globals__)
    exec(compile(tree,'<private-visible-detour-native-update>','exec'),namespace)
    result=namespace[native_method.__name__]
    identity=dict(configuration=copy.deepcopy(VISIBLE_DETOUR_CONTROL),ast_changes=counts,original_method_unchanged=True)
    _CACHE[native_method]=(result,identity);return _CACHE[native_method]


def classify_probe(probe):
    from oracle_route_follow import audit_route_record
    audit_route_record(probe)
    if probe['state']=='direct_ground_segment_retained':return 'direct_original'
    if not probe['queries'] or probe['queries'][0]['kind']!='direct_target' or probe['queries'][0]['valid'] is not False:
        raise ValueError('Visible detour needs an explicit strict direct result')
    if probe['state']=='blocked_ground_route_selected':return 'verified_detour'
    if probe['state']=='route_standoff_reached_stopped':return 'verified_route_standoff_hold'
    if probe['state'] in ('native_path_unavailable_stopped','native_path_empty_or_short_stopped',
        'native_path_endpoint_mismatch_stopped','native_path_segment_invalid_stopped','no_verified_lookahead_stopped'):
        return 'known_unavailable_hold'
    raise ValueError('Unknown visible detour route state')


def replay_probe_command(probe,body_cmd,current,target):
    """Reuse only this tick's exact geometry; no second native planner query."""
    from oracle_route_follow import route_follow_command
    inputs=probe['inputs'];index=0;plans=0
    for key,value in [('current_position_world',current),('observed_target_position_world',target)]:
        if not np.array_equal(np.asarray(value,dtype=float),np.asarray(inputs[key],dtype=float)):
            raise ValueError('Visible detour pose changed before motion')
    def path(a,b):
        nonlocal index
        if index>=len(probe['queries']):raise ValueError('Unrecorded detour query')
        q=probe['queries'][index];index+=1
        if not np.array_equal(a,q['start_position_world']) or not np.array_equal(b,q['end_position_world']):raise ValueError('Detour query changed')
        return q['valid']
    def plan(a,b):
        nonlocal plans
        plans+=1;return copy.deepcopy(probe['native_path_points_world'])
    command,record=route_follow_command(body_cmd,current_position=current,target_position=target,
        forward=inputs['forward_world'],left=inputs['left_world'],forward_limit=inputs['forward_limit_mps'],
        lateral_limit=inputs['lateral_limit_mps'],allow_navigation=True,too_close=False,
        motion_type=inputs['motion_type'],path_is_valid=path,plan_path=plan)
    if index!=len(probe['queries']) or plans!=int(probe['planner_called']):raise ValueError('Unused detour geometry')
    merged=copy.deepcopy(probe);merged.update(record);merged['geometry_reused_from_visible_precheck']=True
    return np.asarray(command,dtype=np.float32),merged
