"""Independent retained-pose, camera and oracle visual-loss control checks."""
import math
import numpy as np
from oracle_visual_gate import OracleVisualGate, target_visibility


# Reviewed native stage_util.py and its CPU Gf.Rotation binding, independently
# pinned here rather than trusting a diagnostic's claim about rotation units.
PINNED_CHARACTER_CREATION_API_SHA256 = 'b5cb61f5f681ceeb2263de26e30baa0b19daa5c5675cb32ce96e05e317fdc0c7'


def audit_native_creation_position(request,source_position):
    """Verify the actual pinned Float3 representation, never an enlarged snap."""
    if 'native_location_world' not in request:return None
    native=_vector(request['native_location_world'],3,'native creation position')
    if 'native_expected_float32_world' in request:
        import struct
        expected=[struct.unpack('f',struct.pack('f',v))[0] for v in source_position]
        declared=_vector(request['native_expected_float32_world'],3,'declared native Float3 representation')
        quantization=math.dist(expected,source_position)
        if declared!=expected or native!=expected:
            raise ValueError('Native creation differs from independently rounded source Float3 position')
        if abs(_number(request.get('native_float32_quantization_m'),'native Float3 quantization')-quantization)>1e-12:
            raise ValueError('Recorded native Float3 quantization differs')
        return dict(representation='independently_verified_exact_Float3',source_quantization_m=quantization,additional_displacement_m=0.)
    if math.dist(native,source_position)>1e-6:
        raise ValueError('Native creation changed the authored source position')
    return dict(representation='legacy_absolute_tolerance',additional_displacement_m=math.dist(native,source_position))


def _same_computed_yaw(actual,expected):
    # libm atan may differ by a few ULP across Linux recording/macOS audit.
    # This is only derived-value replay; no visual or motion threshold changes.
    if actual is None or expected is None:return actual is None and expected is None
    if (isinstance(actual,bool) or not isinstance(actual,(float,int))
            or not math.isfinite(actual) or not math.isfinite(expected)):return False
    return abs(actual-expected)<=4*max(math.ulp(float(actual)),math.ulp(float(expected)))


def _unit(vector):
    length = math.sqrt(sum(x*x for x in vector))
    if length < 1e-10 or not math.isfinite(length):
        raise ValueError('Invalid camera direction')
    return [x/length for x in vector]


def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def _basis(camera):
    forward = _unit([b-a for a,b in zip(camera['eye'],camera['focus_world'])])
    right = _unit(_cross(forward,[0.,0.,1.]))
    return [right,_cross(right,forward),[-x for x in forward]]


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Invalid '+label)
    return float(value)


def _vector(value, dimensions, label):
    if not isinstance(value, (list, tuple)) or len(value) != dimensions:
        raise ValueError('Missing or invalid '+label)
    return [_number(x,label) for x in value]


def _count(value, label):
    if isinstance(value,bool) or not isinstance(value,int) or value<0:
        raise ValueError('Invalid '+label)
    return value


def _distribution(values):
    histogram={}
    for value in values:
        key=str(round(value,12) if abs(value)>1e-12 else 0.)
        histogram[key]=histogram.get(key,0)+1
    return dict(count=len(values),histogram=histogram,minimum=min(values) if values else None,
                maximum=max(values) if values else None,
                mean=sum(values)/len(values) if values else None)


def _sha256(value, label):
    if (not isinstance(value,str) or len(value)!=64
            or any(character not in '0123456789abcdef' for character in value)):
        raise ValueError('Missing or invalid '+label+' SHA256')
    return value


def _audit_strict_path_record(record,start,end,configuration,label):
    if (not isinstance(record,dict) or type(record.get('version')) is not int or record['version']!=1
            or record.get('configuration')!=configuration or type(record.get('valid')) is not bool
            or record.get('error') is not None):
        raise ValueError('Missing/unknown strict actual '+label+' geometry evidence')
    if (math.dist(_vector(record.get('start_position_world'),3,label+' start'),start)>2e-6
            or math.dist(_vector(record.get('end_position_world'),3,label+' end'),end)>2e-6):
        raise ValueError('Actual '+label+' geometry coordinates differ from motion')
    expected=[('start',0,start,configuration['endpoint_snap_m']),
              ('end',1,end,configuration['endpoint_snap_m'])]
    first,last=np.asarray(start,dtype=np.float32),np.asarray(end,dtype=np.float32)
    length=float(np.linalg.norm(last[:2]-first[:2]))
    if length>=1e-6:
        steps=max(2,int(math.ceil(length/configuration['sample_spacing_m'])))
        expected.extend(('interior',index,(first+(last-first)*(float(index)/float(steps))).tolist(),
                         configuration['interior_snap_limit_m']) for index in range(1,steps))
    queries=record.get('queries')
    if not isinstance(queries,list) or not 1<=len(queries)<=len(expected):
        raise ValueError('Missing strict actual '+label+' query sequence')
    validities=[]
    for query,(kind,index,point,limit) in zip(queries,expected):
        if (not isinstance(query,dict) or query.get('kind')!=kind
                or type(query.get('sample_index')) is not int or query['sample_index']!=index
                or math.dist(_vector(query.get('requested_position_world'),3,label+' query'),point)>2e-6
                or query.get('snap_limit_m')!=limit or query.get('error') is not None
                or _count(query.get('native_query_calls'),label+' actual native query calls')!=1
                or type(query.get('valid')) is not bool):
            raise ValueError('Strict actual '+label+' query order/threshold differs')
        if query.get('status')=='projected':
            closest=_vector(query.get('closest_position_world'),3,label+' closest point')
            snap=math.dist(closest[:2],_vector(query['requested_position_world'],3,label+' requested point')[:2])
            if (abs(_number(query.get('xy_snap_m'),label+' XY snap')-snap)>1e-8
                    or query['valid'] is not (snap<=limit)):
                raise ValueError('Strict actual '+label+' snap/result disagrees')
        elif query.get('status')=='unavailable':
            if (query.get('closest_position_world') is not None or query.get('xy_snap_m') is not None
                    or query['valid'] is not False):
                raise ValueError('Unavailable actual '+label+' query fabricated geometry')
        else:
            raise ValueError('Unknown actual '+label+' geometry cannot pass')
        validities.append(query['valid'])
    if record['valid']:
        if len(queries)!=len(expected) or not all(validities) or record.get('first_failure') is not None:
            raise ValueError('Actual '+label+' segment lacks complete verified samples')
    elif (not all(validities[:-1]) or validities[-1]
            or type(record.get('first_failure')) is not int or record['first_failure']!=len(queries)-1):
        raise ValueError('Actual '+label+' first failure evidence differs')
    return record['valid'],len(queries)


def audit_post_projection_navmesh(projection,current,native,applied,configuration):
    """Verify actual native/applied segments independently of selector caches."""
    guard=projection.get('post_projection_navmesh')
    rejected=projection.get('projection_navmesh_rejected')
    if not isinstance(guard,dict) or type(rejected) is not bool:
        raise ValueError('Missing strict actual post-projection geometry guard')
    native_valid,native_calls=_audit_strict_path_record(guard.get('native_segment'),current,native,
                                                      configuration,'native segment')
    if guard['native_segment']['queries'][0]['valid'] is not True:
        raise ValueError('Actual current position is not strictly valid')
    applied_valid,applied_calls=_audit_strict_path_record(guard.get('applied_segment'),current,applied,
                                                        configuration,'applied segment')
    if not applied_valid or rejected is not (not native_valid):
        raise ValueError('Actual applied segment is unsafe or geometry rejection differs')
    reused=guard.get('applied_reused_native')
    expected_reuse=not (projection['native_rejected'] or projection['retreat_rejected'] or rejected
                       or projection.get('intentional_hold_rejected_native_motion',False))
    if type(reused) is not bool or reused is not expected_reuse:
        raise ValueError('Actual applied geometry reuse differs from rejection state')
    if reused and guard['applied_segment']!=guard['native_segment']:
        raise ValueError('Actual applied geometry claimed a different reused native segment')
    calls=guard.get('calls')
    if (not isinstance(calls,dict) or _count(calls.get('path'),'post-projection path calls')!=(1 if reused else 2)
            or _count(calls.get('query'),'post-projection native query calls')!=native_calls+(0 if reused else applied_calls)):
        raise ValueError('Actual post-projection geometry callback counts differ')
    return rejected


def _audit_native_small_step(record,config,current,requested):
    if (not isinstance(record,dict) or record.get('policy')!=config.get('native_projection_small_step_policy')
            or record.get('native_source_sha256')!=config.get('native_projection_source_sha256')
            or record.get('native_method_sha256')!=config.get('native_projection_method_sha256')
            or record.get('original_condition')!='step_len < min_motion_step'
            or record.get('replacement_condition')!='step_len == 0.0'
            or type(record.get('replaced_conditions')) is not int or record['replaced_conditions']!=1
            or record.get('original_method_unchanged') is not True or record.get('navmesh_available') is not True):
        raise ValueError('Missing single-condition native projection repair identity')
    epsilon=_number(record.get('stuck_move_epsilon_m'),'native actual stuck epsilon')
    old_limit=max(.002,epsilon*.2)
    step=float(np.linalg.norm(np.asarray(requested,dtype=np.float32)[:2]-np.asarray(current,dtype=np.float32)[:2]))
    if (epsilon<0. or _number(record.get('original_min_motion_step_m'),'original native deadzone')!=old_limit
            or _number(record.get('requested_float32_xy_step_m'),'actual float32 requested step')!=step
            or record.get('exact_zero_xy_step') is not (step==0.)
            or record.get('original_positive_deadzone_would_skip') is not (0.<step<old_limit)):
        raise ValueError('Native small-step classification disagrees with the real requested displacement')


def _npc_snapshot_predictor(snapshot,npc,config,manifest,position,decision,horizon_seconds):
    expected=config.get('stationary_hold_expected_npc_paths')
    skels=manifest.get('character_skel_paths');roots=manifest.get('character_paths');target=manifest.get('target')
    if (not isinstance(skels,dict) or not isinstance(roots,dict) or set(skels)!=set(roots) or target not in skels
            or any(not isinstance(skels[n],str) or not isinstance(roots[n],str)
                or not (skels[n]==roots[n] or skels[n].startswith(roots[n]+'/')) for n in roots)
            or not isinstance(expected,list) or expected!=sorted(path for name,path in skels.items() if name!=target)
            or len(set(expected))!=len(expected)):
        raise ValueError('Stationary NPC identities are not bound to all manifest characters')
    if (not isinstance(snapshot,dict) or snapshot.get('source')!='complete_native_dynamic_obstacle_estimates'
            or snapshot.get('snapshot_complete') is not True or snapshot.get('expected_npc_paths')!=expected
            or math.dist(_vector(snapshot.get('current_position_xy'),2,'stationary snapshot robot'),position[:2])>1e-8
            or abs(_number(snapshot.get('snapshot_world_time'),'stationary snapshot time')
                -_number(decision.get('applied_world_time'),'stationary control time'))>1e-8):
        raise ValueError('Stationary NPC snapshot is missing, stale or unbound')
    horizon=_number(snapshot.get('horizon_seconds'),'stationary snapshot horizon')
    clearance=_number(snapshot.get('clearance_margin_setting_m'),'stationary closing clearance')
    if (horizon!=config.get('stationary_hold_prediction_horizon_seconds') or horizon!=horizon_seconds
            or clearance!=config.get('stationary_hold_clearance_margin_m') or horizon<=0 or clearance<0):
        raise ValueError('Stationary NPC prediction parameters changed')
    obstacles=snapshot.get('obstacles')
    if not isinstance(obstacles,list) or len(obstacles)!=len(expected) or len(obstacles)!=npc['obstacle_count']:
        raise ValueError('Stationary NPC snapshot dropped an expected actor')
    paths=[];states=[]
    for obstacle in obstacles:
        if not isinstance(obstacle,dict):raise ValueError('Unknown stationary NPC state')
        paths.append(obstacle.get('path'))
        xy=_vector(obstacle.get('position_xy'),2,'stationary NPC position')
        velocity=_vector(obstacle.get('estimated_velocity_xy_mps'),2,'stationary NPC velocity')
        radius=_number(obstacle.get('combined_radius_m'),'stationary NPC combined radius')
        if radius<0:raise ValueError('Negative stationary NPC radius')
        states.append((xy,velocity,radius))
    if any(not isinstance(p,str) for p in paths) or sorted(paths)!=expected or len(set(paths))!=len(paths):
        raise ValueError('Stationary NPC snapshot identities are incomplete or ambiguous')
    def predict(candidate):
        margins=[];closing=False
        for xy,velocity,radius in states:
            relative=[a-b for a,b in zip(xy,position[:2])]
            speed=[a-b for a,b in zip(velocity,candidate)]
            speed2=sum(v*v for v in speed)
            t=max(0.,min(horizon,-sum(p*v for p,v in zip(relative,speed))/speed2)) if speed2>1e-8 else 0.
            margins.append(math.hypot(*[p+v*t for p,v in zip(relative,speed)])-radius)
            distance=math.hypot(*relative)
            if (distance>1e-6 and distance-radius<max(.08,min(.18,clearance*1.5))
                    and sum(p*v for p,v in zip(relative,speed))/distance<0.):closing=True
        return min(margins) if margins else 0.,closing
    return predict


def _audit_stationary_npc_snapshot(hold,npc,config,manifest,position,preferred,decision):
    predict=_npc_snapshot_predictor(hold.get('snapshot'),npc,config,manifest,position,decision,hold.get('horizon_seconds'))
    before,before_closing=predict(preferred);after,after_closing=predict([0.,0.])
    if (abs(before-npc['baseline_margin_m'])>1e-6 or before_closing is not npc['baseline_closing']
            or abs(after-npc['selected_margin_m'])>1e-6 or after_closing is not npc['selected_closing']
            or after<0. or after_closing):
        raise ValueError('Stationary NPC snapshot disagrees with real predicted margins/closing')


def _audit_candidate_npc_constraints(d,npc,config,manifest,decision,by_id):
    """Recompute every invoked predicate, including rejected candidates.

    Geometry remains independently audited by the caller. No result from this
    function supplies a runtime velocity or substitutes for a real path query.
    """
    position=_vector(d.get('current_position_world'),3,'NPC robot position')
    preferred=_vector(d.get('preferred_velocity_world_mps'),2,'NPC preferred velocity')
    selected=_vector(d.get('selected_velocity_world_mps'),2,'NPC selected velocity')
    predict=_npc_snapshot_predictor(npc.get('snapshot'),npc,config,manifest,position,decision,
        config.get('stationary_hold_prediction_horizon_seconds'))
    before,before_closing=predict(preferred);after,after_closing=predict(selected)
    if (abs(before-_number(npc.get('baseline_margin_m'),'NPC baseline'))>1e-6
            or before_closing is not npc.get('baseline_closing')
            or abs(after-_number(npc.get('selected_margin_m'),'NPC selected'))>1e-6
            or after_closing is not npc.get('selected_closing')):
        raise ValueError('Complete NPC snapshot disagrees with selected/baseline prediction')
    # Reconstruct the fixed existing direction set so omitted rejected options
    # cannot masquerade as a complete trace. Do not import the selector here.
    forward=np.array(_vector(d.get('forward_world'),2,'NPC forward'))
    left=np.array(_vector(d.get('left_world'),2,'NPC left'))
    pf=np.array(preferred);delta=np.array(d['observed_target_position_world'][:2])-position[:2]
    length=float(np.linalg.norm(delta));direction=delta/length if length>1e-8 else np.zeros(2)
    fl=_number(d.get('forward_limit_mps'),'NPC forward limit');ll=_number(d.get('lateral_limit_mps'),'NPC lateral limit')
    def cap(v):
        return v*min(1.,fl/max(abs(float(np.dot(v,forward))),1e-12),ll/max(abs(float(np.dot(v,left))),1e-12))
    options=[('preferred',pf),('slower',cap(.5*pf)),('stop',np.zeros(2))]
    if d.get('allow_lateral'):
        lateral=_number(config.get('lateral_delta_mps'),'NPC lateral delta')
        options.extend([('left',cap(pf+lateral*left)),('right',cap(pf-lateral*left))])
        if length>1e-8:
            tangent=np.array([-direction[1],direction[0]])
            for prefix,maximum in (('tangent',lateral),('tangent_wide',_number(config.get('wide_tangent_delta_mps'),'NPC wide delta'))):
                low,high=-maximum,maximum
                for axis,limit in ((forward,fl),(left,ll)):
                    base=float(np.dot(pf,axis));slope=float(np.dot(tangent,axis))
                    if abs(slope)<1e-12:
                        if abs(base)>limit+1e-9:low,high=1.,0.;break
                    else:
                        bounds=sorted(((-limit-base)/slope,(limit-base)/slope))
                        low,high=max(low,bounds[0]),min(high,bounds[1])
                if low<=0.<=high:
                    for name,k in ((prefix+'_left',high),(prefix+'_right',low)):
                        v=pf+k*tangent
                        if abs(k)>1e-8 and all(np.linalg.norm(v-old)>1e-8 for _,old in options):options.append((name,v))
    if d.get('too_close') is False:options.append(('safe_hold',np.zeros(2)))
    checks=d.get('candidate_admissibility');predictions=npc.get('candidate_predictions')
    if (not isinstance(checks,list) or len(checks)!=len(options) or len(checks)!=d.get('candidate_count')
            or not isinstance(predictions,list) or len(predictions)!=d.get('calls',{}).get('admissible')):
        raise ValueError('Missing complete candidate NPC predicate trace')
    blocked=False;scored=False;wide_enabled=None;callback_index=0;early_clear=False;selected_mode=None
    for (name,expected_velocity),check in zip(options,checks):
        if (not isinstance(check,dict) or check.get('id')!=name
                or math.dist(_vector(check.get('velocity_world_mps'),2,'candidate NPC velocity'),expected_velocity)>1e-8):
            raise ValueError('Candidate NPC identity/velocity set changed')
        v=check['velocity_world_mps'];status='checked'
        if early_clear:status='not_reached'
        elif name=='safe_hold' and (not blocked or scored):status='skipped_hold_trigger'
        elif name.startswith('tangent_wide_'):
            if wide_enabled is None:wide_enabled=blocked and not scored
            if not wide_enabled:status='skipped_wide_trigger'
        if (status=='checked' and name!='safe_hold' and d.get('too_close')
                and float(np.dot(v,direction))>min(0.,float(np.dot(pf,direction)))+1e-6):status='skipped_retreat'
        if check.get('status')!=status:
            raise ValueError('Candidate predicate trace skipped or invented a control branch')
        geometry=by_id.get(name)
        if status!='checked':
            if any(check.get(k) is not None for k in ('mode','eligible','callback_index')) or geometry is not None:
                raise ValueError('Skipped candidate claimed a predicate or geometry evaluation')
            continue
        mode='stationary_absolute' if name=='safe_hold' else ('preferred_blocked_absolute' if blocked else 'native_relative')
        if (check.get('mode')!=mode or type(check.get('callback_index')) is not int
                or check['callback_index']!=callback_index or callback_index>=len(predictions)):
            raise ValueError('NPC absolute fallback preceded the real preferred first-path failure')
        prediction=predictions[callback_index];callback_index+=1
        margin,closing=predict(v)
        eligible=(margin>=0. and not closing) if mode!='native_relative' else (
            npc['obstacle_count']==0 or (margin>=before-1e-6 and (not closing or before_closing)))
        if (not isinstance(prediction,dict) or prediction.get('mode')!=mode
                or math.dist(_vector(prediction.get('velocity_world_mps'),2,'recorded NPC velocity'),v)>1e-12
                or abs(_number(prediction.get('minimum_predicted_margin_m'),'candidate NPC margin')-margin)>1e-6
                or type(prediction.get('closing')) is not bool or prediction['closing'] is not closing
                or type(prediction.get('eligible')) is not bool or prediction['eligible'] is not eligible
                or type(check.get('eligible')) is not bool or check['eligible'] is not eligible
                or (geometry is not None) is not eligible):
            raise ValueError('Candidate NPC predicate disagrees with the complete real snapshot')
        if name=='safe_hold':
            hold=npc.get('stationary_hold')
            if (d.get('stationary_hold_attempted') is not True or not isinstance(hold,dict)
                    or hold.get('snapshot')!=npc['snapshot'] or hold.get('obstacle_count')!=npc['obstacle_count']
                    or hold.get('horizon_seconds')!=config['stationary_hold_prediction_horizon_seconds']
                    or math.dist(_vector(hold.get('velocity_world_mps'),2,'held velocity'),v)>1e-12
                    or abs(_number(hold.get('minimum_predicted_margin_m'),'held margin')-margin)>1e-6
                    or hold.get('closing') is not closing or hold.get('eligible') is not eligible):
                raise ValueError('Attempted stationary hold lost its accepted/rejected NPC evidence')
        if name==d.get('selected_id'):
            if not eligible or math.dist(v,selected)>1e-8:raise ValueError('Selected velocity lacks its own admissibility evidence')
            selected_mode=mode
        if geometry is not None:
            samples=geometry.get('horizons',[])
            if name=='preferred' and samples and samples[0].get('path_valid') is False:blocked=True
            scored=scored or geometry.get('evaluated') is True
            early_clear=name=='preferred' and geometry.get('evaluated') is True and geometry.get('los',0)>=1.-1e-12
    if callback_index!=len(predictions) or selected_mode is None:
        raise ValueError('NPC predicate trace has unused callbacks or no checked selection')
    hold_checks=[c for c in checks if c['id']=='safe_hold' and c['status']=='checked']
    if not hold_checks and (npc.get('stationary_hold') is not None or d.get('stationary_hold_attempted') is not False):
        raise ValueError('Unattempted stationary hold claimed evidence')
    return selected_mode=='preferred_blocked_absolute'


def audit_authored_human_spawn(rows, manifest):
    """Bind native creation requests to retained actual pre-motion AG poses.

    The rollout auditor separately hashes the retained original episode and
    compares its spawn fields. This function checks the manifest binding and
    actual AG pose evidence; a creation-success flag cannot establish a pose.
    Older manifests without this optional feature keep their original audit.
    """
    creation=manifest.get('authored_human_spawn')
    initial=manifest.get('authored_human_spawn_pre_motion')
    declared_convention=manifest.get('authored_human_spawn_heading_convention')
    if creation is None and initial is None and declared_convention is None:
        return None
    if not isinstance(creation,dict) or not isinstance(initial,dict):
        raise ValueError('Missing authored human creation or pre-motion AG pose evidence')
    source_sha=_sha256(manifest.get('source_sha256'),'manifest source')
    if _sha256(creation.get('source_sha256'),'authored creation source')!=source_sha:
        raise ValueError('Authored creation source SHA256 differs from manifest source')
    if (type(creation.get('version')) is not int or creation['version'] not in (1,2)
            or creation.get('scope')!='initial_creation_only'
            or creation.get('native_api')!='CharacterUtil.load_character_usd_to_stage'
            or creation.get('native_heading_units')!='degrees'
            or creation.get('native_api_source_sha256')!=PINNED_CHARACTER_CREATION_API_SHA256):
        raise ValueError('Authored creation lacks the pinned initial native degree API contract')
    if ('source_heading_units' in creation and creation['source_heading_units']!='radians'
            or 'motion_transform_writes_by_adapter' in creation
            and creation['motion_transform_writes_by_adapter'] is not False):
        raise ValueError('Authored creation changed source units or its initial-creation-only scope')
    explicit_convention='source_heading_convention' in creation
    convention=creation.get('source_heading_convention','legacy_native_z_yaw')
    if convention not in ('legacy_native_z_yaw','world_forward_xy'):
        raise ValueError('Unknown authored source heading convention')
    modern=creation['version']==2
    if (modern and not explicit_convention
            or declared_convention is not None and declared_convention!=convention
            or modern and declared_convention!=convention
            or not explicit_convention and initial.get('source_heading_convention') is not None
            or initial.get('source_heading_convention',None if modern else convention)!=convention):
        raise ValueError('Missing/inconsistent explicit authored heading convention')
    offset=math.pi/2 if convention=='world_forward_xy' else 0.
    if explicit_convention:
        if (_vector(creation.get('native_model_forward_axis'),3,'native model forward axis')!=[0.,-1.,0.]
                or abs(_number(creation.get('native_z_yaw_offset_rad'),'native Z yaw offset')-offset)>1e-12):
            raise ValueError('Authored heading axis/offset differs from independently required convention')
    paths=manifest.get('character_paths')
    requested=creation.get('characters')
    observed=initial.get('characters')
    if (not isinstance(paths,dict) or not paths
            or not isinstance(requested,dict) or not isinstance(observed,dict)
            or set(requested)!=set(paths) or set(observed)!=set(paths)
            or any(not isinstance(name,str) or not name for name in paths)
            or any(not isinstance(path,str) or not path.startswith('/') for path in paths.values())
            or len(set(paths.values()))!=len(paths)):
        raise ValueError('Authored creation/pre-motion character names or prim paths disagree')
    if not explicit_convention and any('source_heading_convention' in record
            for records in (requested,observed) for record in records.values()
            if isinstance(record,dict)):
        raise ValueError('New per-character heading evidence cannot use implicit legacy convention')
    if (initial.get('phase')!='before_first_physics_control'
            or initial.get('annotation_frozen') is not True
            or initial.get('character_barrier_open') is not False):
        raise ValueError('Authored AG poses were not recorded under the pre-motion frozen barrier')
    world_time=_number(initial.get('world_time'),'pre-motion AG world time')
    if world_time<0:
        raise ValueError('Invalid pre-motion AG world time')
    control_times=[]
    for row in rows:
        if not isinstance(row,dict):
            raise ValueError('Invalid row for authored pre-motion clock audit')
        decisions=row.get('oracle_visual_substeps',[])
        if not isinstance(decisions,list):
            raise ValueError('Invalid retained control decisions for pre-motion clock audit')
        for decision in decisions:
            if not isinstance(decision,dict):
                raise ValueError('Invalid retained control decision for pre-motion clock audit')
            control_times.append(_number(decision.get('applied_world_time'),'first control world time'))
    first_control=min(control_times) if control_times else None
    if first_control is not None and world_time>first_control+1e-6:
        raise ValueError('Authored AG pose was recorded after physical control began')
    positions=[];yaw_errors=[];characters={}
    for name,path in paths.items():
        request=requested[name];actual=observed[name]
        if not isinstance(request,dict) or not isinstance(actual,dict):
            raise ValueError('Missing authored native creation or actual AG pose: '+name)
        if (request.get('creation_status')!='created'
                or _count(request.get('native_creation_calls'),'native creation calls')!=1
                or request.get('created_prim_path')!=path):
            raise ValueError('Authored native creation did not complete exactly once at its recorded prim: '+name)
        if 'native_api_calls' in request and _count(request['native_api_calls'],'native API calls')!=1:
            raise ValueError('Authored native API did not execute exactly once: '+name)
        source_position=_vector(request.get('source_position_world'),3,'authored source position')
        source_yaw=_number(request.get('source_yaw_rad'),'authored source yaw radians')
        native_heading=_number(request.get('native_heading_degrees'),'native creation heading degrees')
        expected_native_yaw=source_yaw+offset
        expected_heading=math.degrees(expected_native_yaw)
        if not math.isfinite(expected_heading) or abs(native_heading-expected_heading)>1e-6:
            raise ValueError('Authored radians/convention were not passed as native creation degrees: '+name)
        expected_body_yaw=source_yaw if convention=='world_forward_xy' else source_yaw-math.pi/2
        expected_body_forward=[math.cos(expected_body_yaw),math.sin(expected_body_yaw)]
        if explicit_convention:
            if (request.get('source_heading_convention')!=convention
                    or _vector(request.get('native_model_forward_axis'),3,'character native model forward axis')!=[0.,-1.,0.]
                    or abs(_number(request.get('native_z_yaw_offset_rad'),'character native Z yaw offset')-offset)>1e-12
                    or abs(_number(request.get('native_z_yaw_rad'),'character native Z yaw')-expected_native_yaw)>1e-9
                    or abs(_number(request.get('expected_body_forward_world_yaw_rad'),'expected body forward yaw')-expected_body_yaw)>1e-9
                    or modern and math.dist(_vector(request.get('expected_body_forward_world_xy'),2,'expected body forward XY'),expected_body_forward)>1e-9
                    or convention=='world_forward_xy' and abs(_number(request.get('source_world_forward_yaw_rad'),'source world forward yaw')-source_yaw)>1e-9):
                raise ValueError('Authored heading metadata differs from independently computed source convention: '+name)
        creation_position_proof=audit_native_creation_position(request,source_position)
        if actual.get('status')!='recorded':
            raise ValueError('Missing actual recorded pre-motion AG pose: '+name)
        actual_position=_vector(actual.get('ag_position_world'),3,'actual pre-motion AG position')
        quaternion=_vector(actual.get('ag_quaternion_xyzw'),4,'actual pre-motion AG XYZW quaternion')
        norm=math.sqrt(sum(value*value for value in quaternion))
        if not math.isfinite(norm) or abs(norm-1.)>1e-3:
            raise ValueError('Actual pre-motion AG quaternion is not unit length: '+name)
        x,y,z,w=[value/norm for value in quaternion]
        actual_yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        yaw_error=abs(math.atan2(math.sin(actual_yaw-expected_native_yaw),math.cos(actual_yaw-expected_native_yaw)))
        actual_body_forward=[2*(z*w-x*y),2*(x*x+z*z)-1.,-2*(y*z+x*w)]
        body_heading_defined=math.hypot(*actual_body_forward[:2])>=1e-8
        if (modern or convention=='world_forward_xy') and not body_heading_defined:
            raise ValueError('Actual native minusY body forward has no finite XY heading: '+name)
        actual_body_yaw=math.atan2(actual_body_forward[1],actual_body_forward[0]) if body_heading_defined else None
        body_error=(abs(math.atan2(math.sin(actual_body_yaw-expected_body_yaw),math.cos(actual_body_yaw-expected_body_yaw)))
                    if body_heading_defined else None)
        if modern:
            if (actual.get('source_heading_convention')!=convention
                    or abs(_number(actual.get('expected_native_z_yaw_rad'),'pre-motion expected native Z yaw')-expected_native_yaw)>1e-9
                    or abs(math.atan2(math.sin(_number(actual.get('actual_native_z_yaw_rad'),'pre-motion native Z yaw')-actual_yaw),math.cos(actual['actual_native_z_yaw_rad']-actual_yaw)))>1e-9
                    or math.dist(_vector(actual.get('ag_body_forward_world'),3,'pre-motion minusY body forward'),actual_body_forward)>1e-8
                    or abs(math.atan2(math.sin(_number(actual.get('body_forward_world_yaw_rad'),'pre-motion body yaw')-actual_body_yaw),math.cos(actual['body_forward_world_yaw_rad']-actual_body_yaw)))>1e-9
                    or abs(_number(actual.get('body_forward_yaw_error_rad'),'pre-motion body yaw error')-body_error)>1e-9):
                raise ValueError('Pre-motion heading metadata differs from actual quaternion/source convention: '+name)
        if (modern or convention=='world_forward_xy') and body_error>.05+1e-9:
            raise ValueError('Actual pre-motion minusY body heading differs from authored convention: '+name)
        position_error=math.dist(actual_position,source_position)
        if position_error>.05+1e-9 or yaw_error>.05+1e-9:
            raise ValueError('Actual pre-motion AG pose differs from authored position/yaw: '+name)
        positions.append(position_error);yaw_errors.append(yaw_error)
        characters[name]=dict(native_creation_position_proof=creation_position_proof,prim_path=path,source_position_world=source_position,
            source_yaw_rad=source_yaw,native_heading_degrees=native_heading,
            actual_ag_position_world=actual_position,actual_ag_yaw_rad=actual_yaw,
            position_error_m=position_error,wrapped_yaw_error_rad=yaw_error,
            source_heading_convention=convention,expected_native_z_yaw_rad=expected_native_yaw,
            expected_body_forward_world_xy=expected_body_forward,
            actual_body_forward_world=actual_body_forward,
            actual_body_forward_world_yaw_rad=actual_body_yaw,
            body_forward_yaw_error_rad=body_error,
            body_forward_heading_verified=modern or convention=='world_forward_xy')
    return dict(passed=True,scope='initial_creation_only',characters=characters,
        source_heading_convention=convention,legacy_implicit_convention=not explicit_convention,
        source_sha256=source_sha,manifest_source_sha256_match=True,
        native_api_source_sha256=PINNED_CHARACTER_CREATION_API_SHA256,
        position_tolerance_m=.05,wrapped_yaw_tolerance_rad=.05,
        maximum_position_error_m=max(positions),maximum_wrapped_yaw_error_rad=max(yaw_errors),
        pre_motion_world_time=world_time,first_control_world_time=first_control,
        pre_motion_control_clock_verified=first_control is not None,
        boundary='Retained native creation and actual pre-motion AG poses; raw source binding is checked separately by rollout audit; no motion/route guarantee')


def audit_oracle_occlusion(rows, manifest):
    """Check retained private diagnostics, never infer renderer improvement."""
    if not manifest.get('oracle_occlusion_aware'):
        return None
    if not manifest.get('oracle_visual_guard'):
        raise ValueError('Occlusion oracle requires the visibility guard')
    config=manifest.get('oracle_occlusion_control')
    if not isinstance(config,dict):
        raise ValueError('Missing actual oracle occlusion configuration')
    small_step_policy=config.get('native_projection_small_step_policy')
    if small_step_policy not in (None,'private_oracle_native_projection_zero_float32_xy_step_only'):
        raise ValueError('Unknown native small-step projection policy')
    if small_step_policy is not None and (
            config.get('native_projection_source_sha256')!='9aef78248b5643ad8856a2489630b478fd2d08930ee751cbbe3e1e997cd3aab8'
            or config.get('native_projection_method_sha256')!='da7add468fc1438a69fdcf51916fa52075ccdb03b206c4ca9da0b4a0af6bcffe'):
        raise ValueError('Native small-step projection source identity changed')
    post_projection_policy=config.get('post_projection_geometry_policy')
    if post_projection_policy not in (None,'strict_actual_native_and_applied_segments'):
        raise ValueError('Unknown post-projection geometry policy')
    npc_policy=config.get('npc_admissibility_policy')
    if npc_policy not in (None,'preferred_first_path_false_then_absolute_clearance_for_existing_alternatives'):
        raise ValueError('Unknown private oracle NPC admissibility policy')
    hold_policy=config.get('stationary_hold_policy')
    if hold_policy not in (None,'nonretreat_preferred_first_path_false_no_scored_candidate_clear_stationary_npc_margin'):
        raise ValueError('Unknown stationary hold policy')
    from oracle_blocked_hold import POLICY as BLOCKED_HOLD_POLICY
    if config.get('known_blocked_hold_policy') not in (None,BLOCKED_HOLD_POLICY):
        raise ValueError('Unknown known-blocked hold policy')
    horizons=config.get('horizons_seconds')
    offsets=config.get('body_ray_offsets_m')
    if (not isinstance(horizons,(list,tuple)) or not horizons
            or not isinstance(offsets,(list,tuple)) or not offsets):
        raise ValueError('Missing occlusion geometry sampling configuration')
    horizons=[_number(v,'occlusion horizon') for v in horizons]
    offsets=[_vector(v,3,'occlusion body ray offset') for v in offsets]
    gain_limit=_number(config.get('minimum_visibility_gain'),'occlusion minimum gain')
    maximum_speed=_number(config.get('max_target_speed_mps'),'occlusion forecast maximum speed')
    if (any(v<=0 for v in horizons) or any(b<=a for a,b in zip(horizons,horizons[1:]))
            or not 0<=gain_limit<=1 or maximum_speed<=0):
        raise ValueError('Invalid occlusion configuration ranges')
    if config.get('control_step_horizon_seconds')!=horizons[0]:
        raise ValueError('Occlusion first horizon is not the configured physical control step')
    states={};selected_ids={};calls_total=dict(path=0,ray=0,admissible=0)
    baseline_values=[];selected_values=[];gains=[]
    visible_ticks=lost_ticks=modified_ticks=baseline_missing=retreat_ticks=0
    adaptive_ticks=0; evaluated_window_counts={}
    modification_counter=0;max_command_approach=max_actual_approach=0.
    npc_checked=0;minimum_npc_margin_delta=None;stationary_holds=0
    blocked_holds=blocked_holds_predicted_unsafe=0
    post_geometry_ticks=post_geometry_rejections=post_geometry_paths=post_geometry_queries=post_geometry_reuse=0
    for row in rows[:-1]:
        decisions=row.get('oracle_visual_substeps')
        if not isinstance(decisions,list) or len(decisions)!=manifest.get('decimation'):
            raise ValueError('Missing occlusion per-physics-step decisions')
        for decision in decisions:
            if type(decision.get('allow_navigation')) is not bool:
                raise ValueError('Missing Boolean occlusion navigation eligibility')
            if 'occlusion_avoidance' not in decision:
                raise ValueError('Missing occlusion branch diagnostic')
            diagnostic=decision['occlusion_avoidance']
            if not decision['allow_navigation']:
                lost_ticks+=1
                if diagnostic is None:
                    continue
                if (not isinstance(diagnostic,dict)
                        or diagnostic.get('state')!='visual_loss_no_queries'
                        or diagnostic.get('modified') is not False
                        or diagnostic.get('calls')!=dict(path=0,ray=0,admissible=0)
                        or any(diagnostic.get(k) is not None for k in
                               ('camera_eye_world','observed_target_position_world','target_velocity_used_mps'))):
                    raise ValueError('Occlusion helper queried geometry or target during visual loss')
                continue
            visible_ticks+=1
            from oracle_visible_detour_audit import is_route_hold,audit_visible_detour
            if is_route_hold(decision):
                audit_visible_detour(decision,manifest)
                hold_mode=decision['visible_detour']['mode']
                states[hold_mode]=states.get(hold_mode,0)+1
                continue
            if not isinstance(diagnostic,dict):
                raise ValueError('Missing visible occlusion geometry diagnostic')
            state=diagnostic.get('state')
            if state=='known_blocked_hold':
                from oracle_blocked_hold import audit_blocked_hold
                verified=audit_blocked_hold(decision,manifest)
                counter=_count(diagnostic.get('modified_decision_count'),'blocked modification count')
                if counter!=modification_counter+int(verified['modified']):
                    raise ValueError('Blocked hold modification counter lost a decision')
                modification_counter=counter;modified_ticks+=int(verified['modified'])
                blocked_holds+=1;blocked_holds_predicted_unsafe+=int(not verified['stationary_predicted_safe'])
                baseline_missing+=1;retreat_ticks+=int(diagnostic['too_close'])
                for key in calls_total:calls_total[key]+=diagnostic['calls'][key]
                states[state]=states.get(state,0)+1;selected_ids['blocked_hold']=selected_ids.get('blocked_hold',0)+1
                post_geometry_ticks+=1;post_geometry_rejections+=int(verified['geometry_rejected'])
                post_geometry_paths+=verified['projection_paths'];post_geometry_queries+=verified['projection_queries']
                post_geometry_reuse+=int(verified['projection_reused'])
                continue
            if (state not in ('preferred_fully_clear','preferred_retained','visibility_velocity_selected','feasible_velocity_selected')
                    or diagnostic.get('geometry_error') is not None):
                raise ValueError('Occlusion geometry error, unavailable or unevaluated state: '+str(state))
            if (diagnostic.get('private_oracle_only') is not True
                    or diagnostic.get('applied_before_native_motion_projection') is not True
                    or diagnostic.get('target_pose_source')!='fresh_observation_gated_privileged_pose_history'
                    or diagnostic.get('forecast_source')!='observed_past_constant_velocity'
                    or diagnostic.get('horizons_seconds')!=horizons
                    or diagnostic.get('requested_horizons_seconds')!=horizons
                    or diagnostic.get('control_step_horizon_seconds')!=horizons[0]
                    or diagnostic.get('max_target_speed_mps')!=maximum_speed):
                raise ValueError('Occlusion diagnostic scope/configuration mismatch')
            actual_horizons=diagnostic.get('evaluated_horizons_seconds')
            if not isinstance(actual_horizons,list) or not actual_horizons:
                raise ValueError('Missing actually evaluated occlusion horizons')
            actual_horizons=[_number(value,'actual occlusion horizon') for value in actual_horizons]
            adaptive=diagnostic.get('adaptive_horizon')
            trigger=diagnostic.get('adaptive_horizon_trigger')
            if type(adaptive) is not bool:
                raise ValueError('Missing adaptive occlusion horizon state')
            if adaptive:
                trigger_id=trigger.get('candidate_id') if isinstance(trigger,dict) else None
                alternative_trigger=trigger_id in ('slower','stop','left','right','tangent_left','tangent_right','tangent_wide_left','tangent_wide_right')
                expected_reason=('first_feasible_alternative_later_path_unreachable_after_verified_prefix'
                    if alternative_trigger else 'preferred_later_path_unreachable_after_verified_prefix')
                if (config.get('adaptive_horizon_policy')!='preferred_later_path_failure_uses_all_verified_prefix_horizons'
                        or not 1<=len(actual_horizons)<len(horizons)
                        or actual_horizons!=horizons[:len(actual_horizons)]
                        or diagnostic.get('adaptive_horizon_reason')!=expected_reason
                        or trigger_id not in ('preferred','slower','stop','left','right','tangent_left','tangent_right','tangent_wide_left','tangent_wide_right')
                        or trigger!=dict(candidate_id=trigger_id,failed_horizon_seconds=horizons[len(actual_horizons)],
                                        verified_horizons_seconds=actual_horizons)):
                    raise ValueError('Adaptive occlusion horizon lacks the strict verified-prefix trigger')
                adaptive_ticks+=1
            elif (actual_horizons!=horizons or diagnostic.get('adaptive_horizon_reason') is not None
                    or trigger is not None):
                raise ValueError('Ordinary occlusion horizons differ from requested configuration')
            window_key=','.join(str(value) for value in actual_horizons)
            evaluated_window_counts[window_key]=evaluated_window_counts.get(window_key,0)+1
            eye=_vector(diagnostic.get('camera_eye_world'),3,'actual RGB camera eye')
            position=_vector(diagnostic.get('current_position_world'),3,'occlusion robot position')
            target=_vector(diagnostic.get('observed_target_position_world'),3,'observed target position')
            offset=_vector(diagnostic.get('camera_offset_world'),3,'actual RGB camera offset')
            if (not isinstance(diagnostic.get('camera_prim_path'),str) or not diagnostic['camera_prim_path'].startswith('/')
                    or math.dist(offset,[a-b for a,b in zip(eye,position)])>1e-6):
                raise ValueError('Actual RGB eye/offset evidence is inconsistent')
            bridge=diagnostic.get('navmesh_geometry')
            if (not isinstance(bridge,dict) or bridge.get('query_mode')!='strict_direct_query_closest_point'
                    or bridge.get('interior_sample_dtype')!='float32'):
                raise ValueError('Missing strict native NavMesh geometry bridge')
            radius=_number(bridge.get('agent_radius_m'),'strict native robot radius')
            maximum_snap=_number(bridge.get('max_navmesh_snap_m'),'strict native maximum snap')
            if (radius<=0 or maximum_snap<0 or bridge.get('endpoint_snap_m')!=.05
                    or bridge.get('sample_spacing_m')!=max(.08,min(.25,radius*.5))
                    or bridge.get('interior_snap_limit_m')!=max(.04,min(maximum_snap*.35,radius*.5))):
                raise ValueError('Strict native geometry changed the original radius/sampling/snap constraints')
            geometry_calls=diagnostic.get('calls')
            if not isinstance(geometry_calls,dict):
                raise ValueError('Missing actual geometry callback counts')
            geometry_calls={k:_count(geometry_calls.get(k),'occlusion '+k+' calls') for k in calls_total}
            evaluated=_count(diagnostic.get('candidates_evaluated'),'evaluated occlusion candidates')
            candidates=_count(diagnostic.get('candidate_count'),'occlusion candidates')
            if (not 1<=evaluated<=candidates
                    or geometry_calls['admissible']<evaluated
                    or geometry_calls['path']<evaluated*len(actual_horizons)
                    or geometry_calls['ray']<evaluated*len(actual_horizons)*len(offsets)
                    or geometry_calls['ray']%len(offsets)):
                raise ValueError('Occlusion LOS lacks actual geometry evaluation evidence')
            records=diagnostic.get('candidate_geometry')
            if not isinstance(records,list) or not evaluated<=len(records)<=candidates:
                raise ValueError('Missing candidate geometry cache evidence')
            by_id={};cached_path_calls=cached_ray_calls=0
            candidate_order=('preferred','slower','stop','left','right','tangent_left','tangent_right','tangent_wide_left','tangent_wide_right','safe_hold')
            previous_order=-1
            for record in records:
                if (not isinstance(record,dict) or record.get('id') not in candidate_order
                        or record['id'] in by_id or type(record.get('evaluated')) is not bool):
                    raise ValueError('Invalid or duplicated candidate geometry record')
                order=candidate_order.index(record['id'])
                if order<=previous_order:
                    raise ValueError('Candidate geometry cache is out of actual query order')
                previous_order=order
                if record['id'].startswith('tangent_') and config.get('candidate_direction_policy')!='native_body_sides_plus_target_tangents_with_interval_body_caps':
                    raise ValueError('Target-tangent candidate lacks the configured body-cap interval policy')
                by_id[record['id']]=record
                samples=record.get('horizons')
                if not isinstance(samples,list) or not samples or len(samples)>len(horizons):
                    raise ValueError('Missing candidate horizon path/ray evidence')
                verified={}
                for index,sample in enumerate(samples):
                    if (not isinstance(sample,dict) or sample.get('horizon_seconds')!=horizons[index]
                            or type(sample.get('path_valid')) is not bool):
                        raise ValueError('Candidate geometry did not query the requested prefix in order')
                    ray_count=_count(sample.get('body_ray_count'),'candidate body ray count')
                    clear_count=_count(sample.get('clear_body_rays'),'candidate clear ray count')
                    if (clear_count>ray_count or ray_count>len(offsets)
                            or (sample['path_valid'] and ray_count!=len(offsets))
                            or (not sample['path_valid'] and (ray_count or index!=len(samples)-1))):
                        raise ValueError('Candidate horizon has incomplete or invalid actual geometry')
                    cached_path_calls+=1;cached_ray_calls+=ray_count
                    verified[horizons[index]]=sample
                usable=all(value in verified and verified[value]['path_valid'] for value in actual_horizons)
                if record['evaluated'] is not usable:
                    raise ValueError('Candidate evaluation disagrees with the shared verified window')
                if usable:
                    cache_los=sum(verified[value]['clear_body_rays'] for value in actual_horizons)/(len(actual_horizons)*len(offsets))
                    if (record.get('used_horizons_seconds')!=actual_horizons
                            or abs(_number(record.get('los'),'candidate cached LOS')-cache_los)>1e-12):
                        raise ValueError('Candidate LOS mixed unequal horizon windows')
                elif record.get('used_horizons_seconds')!=[] or record.get('los') is not None:
                    raise ValueError('Rejected candidate claimed unverified LOS')
            if (sum(record['evaluated'] for record in records)!=evaluated
                    or cached_path_calls!=geometry_calls['path'] or cached_ray_calls!=geometry_calls['ray']
                    or geometry_calls['admissible']<len(records)):
                raise ValueError('Actual geometry callback counts disagree with candidate cache')
            if any(record['id'].startswith('tangent_wide_') for record in records):
                regular=[record for record in records if not record['id'].startswith('tangent_wide_') and record['id']!='safe_hold']
                preferred_record=by_id.get('preferred')
                if (config.get('wide_feasible_fallback_policy')!='preferred_first_path_false_and_no_regular_candidate_scored'
                        or not preferred_record or len(preferred_record['horizons'])!=1
                        or preferred_record['horizons'][0]['path_valid'] is not False
                        or any(record['evaluated'] for record in regular)):
                    raise ValueError('Wide tangent queried before all regular candidates were infeasible')
            hold_record=by_id.get('safe_hold')
            hold_attempted=diagnostic.get('stationary_hold_attempted',False)
            if (type(hold_attempted) is not bool or (hold_policy is None and (hold_record is not None or hold_attempted))):
                raise ValueError('Stationary hold lacks an explicit configured policy')
            if hold_policy is not None and 'stationary_hold_attempted' not in diagnostic:
                raise ValueError('Stationary hold eligibility was not recorded')
            if hold_record is not None or hold_attempted:
                preferred_record=by_id.get('preferred')
                ordinary=[record for record in records if record['id']!='safe_hold']
                if (not hold_attempted or diagnostic.get('too_close') is not False
                        or not preferred_record or len(preferred_record['horizons'])!=1
                        or preferred_record['horizons'][0]['path_valid'] is not False
                        or any(record['evaluated'] for record in ordinary)
                        or post_projection_policy!='strict_actual_native_and_applied_segments'):
                    raise ValueError('Stationary hold queried before known ordinary infeasibility or during retreat')
                if hold_record is not None and (not hold_record['evaluated'] or records[-1] is not hold_record
                        or diagnostic.get('selected_id')!='safe_hold' or actual_horizons!=horizons or adaptive):
                    raise ValueError('Selected stationary hold lacks complete geometry evidence')
            if adaptive:
                trigger_record=by_id.get(trigger_id)
                if (not trigger_record or len(trigger_record['horizons'])!=len(actual_horizons)+1
                        or not all(sample['path_valid'] for sample in trigger_record['horizons'][:-1])
                        or trigger_record['horizons'][-1]['path_valid']
                        or not trigger_record['evaluated']):
                    raise ValueError('Adaptive horizon did not originate from a real later path failure')
                trigger_index=records.index(trigger_record)
                if any(record['evaluated'] for record in records[:trigger_index]):
                    raise ValueError('Adaptive horizon changed after an earlier scored candidate')
                if any(len(record['horizons'])>len(actual_horizons) for record in records[trigger_index+1:]):
                    raise ValueError('Later candidates did not retain the locked common window')
            for key,value in geometry_calls.items():
                calls_total[key]+=value
            history=diagnostic.get('history')
            if (not isinstance(history,dict) or history.get('forecast_source')!='observed_past_constant_velocity'
                    or not 1<=_count(history.get('observed_samples_used'),'observed target history samples')<=5
                    or history.get('max_speed_mps')!=maximum_speed):
                raise ValueError('Missing observed-past forecast evidence')
            forecast=_vector(diagnostic.get('target_velocity_used_mps'),3,'observed forecast velocity')
            if math.hypot(*forecast[:2])>maximum_speed+1e-6 or abs(forecast[2])>1e-8:
                raise ValueError('Occlusion forecast velocity exceeds configured bounds')
            baseline=diagnostic.get('baseline_los')
            selected=_number(diagnostic.get('selected_los'),'selected LOS')
            if not 0<=selected<=1:
                raise ValueError('Selected LOS outside range')
            if baseline is not None:
                baseline=_number(baseline,'baseline LOS')
                if not 0<=baseline<=1:
                    raise ValueError('Baseline LOS outside range')
                baseline_values.append(baseline);gains.append(selected-baseline)
            else:
                baseline_missing+=1
            baseline_record=by_id.get('preferred')
            selected_record=by_id.get(diagnostic.get('selected_id'))
            expected_baseline=baseline_record['los'] if baseline_record and baseline_record['evaluated'] else None
            if (baseline!=expected_baseline or not selected_record or not selected_record['evaluated']
                    or selected!=selected_record['los']):
                raise ValueError('Selected/baseline LOS differs from shared-window candidate geometry')
            if baseline is None:
                if (config.get('feasible_fallback_policy')!='preferred_first_path_false_then_first_feasible_alternative_locks_verified_window'
                        or state!='feasible_velocity_selected' or not baseline_record or baseline_record['evaluated']
                        or len(baseline_record['horizons'])!=1
                        or baseline_record['horizons'][0]['path_valid'] is not False
                        or diagnostic.get('selected_id')=='preferred'
                        or (adaptive and not alternative_trigger)):
                    raise ValueError('Feasible fallback lacks a real preferred first-path failure')
            elif state=='feasible_velocity_selected' or (adaptive and alternative_trigger):
                raise ValueError('Feasible fallback invented a preferred LOS baseline')
            selected_values.append(selected)
            preferred=_vector(diagnostic.get('preferred_velocity_world_mps'),2,'native preferred velocity')
            velocity=_vector(diagnostic.get('selected_velocity_world_mps'),2,'selected world velocity')
            if hold_record is not None and math.hypot(*velocity)>1e-12:
                raise ValueError('Stationary hold selected nonzero motion')
            forward=_vector(diagnostic.get('forward_world'),2,'robot forward axis')
            left=_vector(diagnostic.get('left_world'),2,'robot left axis')
            if (abs(math.hypot(*forward)-1)>1e-5 or abs(math.hypot(*left)-1)>1e-5
                    or abs(sum(x*y for x,y in zip(forward,left)))>1e-5):
                raise ValueError('Invalid occlusion body axes')
            limits=[_number(diagnostic.get(k),'occlusion motion limit') for k in ('forward_limit_mps','lateral_limit_mps')]
            components=[sum(x*y for x,y in zip(velocity,axis)) for axis in (forward,left)]
            if (any(v<=0 for v in limits) or any(abs(v)>limit+2e-6 for v,limit in zip(components,limits))
                    or type(diagnostic.get('allow_lateral')) is not bool
                    or (not diagnostic['allow_lateral'] and abs(components[1])>1e-6)):
                raise ValueError('Occlusion selected velocity violates motion limits')
            if diagnostic.get('selected_id','').startswith('tangent_'):
                delta=[a-b for a,b in zip(target[:2],position[:2])];distance=math.hypot(*delta)
                increment=[v-p for v,p in zip(velocity,preferred)]
                if distance<=1e-8 or diagnostic['allow_lateral'] is not True:
                    raise ValueError('Target-tangent selection has no direction or lateral permission')
                direction=[v/distance for v in delta];tangent=[-direction[1],direction[0]]
                coefficient=sum(v*t for v,t in zip(increment,tangent))
                limit=_number(config.get('wide_tangent_delta_mps' if diagnostic['selected_id'].startswith('tangent_wide_') else 'lateral_delta_mps'),'tangent coefficient limit')
                if diagnostic['selected_id'].startswith('tangent_wide_'):
                    regular_limit=_number(config.get('lateral_delta_mps'),'regular tangent coefficient limit')
                    if limit<=regular_limit or abs(coefficient)<=regular_limit+1e-8:
                        raise ValueError('Wide tangent duplicated a regular coefficient')
                if (limit<=0 or abs(coefficient)>limit+1e-6
                        or abs(sum(v*u for v,u in zip(increment,direction)))>1e-6
                        or (coefficient<=0 if diagnostic['selected_id'].endswith('_left') else coefficient>=0)):
                    raise ValueError('Target-tangent selection changed the native target approach component')
            command=_vector(decision.get('command'),3,'applied oracle command')
            projection=diagnostic.get('motion_projection')
            if (not isinstance(projection,dict)
                    or projection.get('applied_after_native_motion_projection') is not True
                    or projection.get('mode') not in ('omni','diff')
                    or any(type(projection.get(key)) is not bool for key in
                           ('native_rejected','retreat_rejected','final_rejected'))):
                raise ValueError('Missing actual native motion projection evidence')
            requested=_vector(projection.get('requested_position_world'),3,'requested motion position')
            small_step=projection.get('native_small_step_policy')
            if small_step_policy is not None:
                _audit_native_small_step(small_step,config,position,requested)
            elif small_step is not None:
                raise ValueError('Undeclared native small-step projection override')
            native_position=_vector(projection.get('native_position_world'),3,'native projected position')
            applied=_vector(projection.get('applied_position_world'),3,'applied projected position')
            actual=_vector(decision.get('robot_position'),3,'applied robot position')
            elapsed=_number(decision.get('applied_dt'),'applied oracle delta time')
            intentional_hold=projection.get('intentional_hold',False)
            hold_rejected=projection.get('intentional_hold_rejected_native_motion',False)
            if (type(intentional_hold) is not bool or type(hold_rejected) is not bool
                    or intentional_hold is not (hold_record is not None)
                    or hold_rejected is not (intentional_hold and native_position!=position)
                    or intentional_hold and (math.dist(applied,position)>1e-12 or math.dist(actual,position)>1e-12)):
                raise ValueError('Stationary hold did not preserve the actual current position or native result')
            rejected=projection['native_rejected'] or projection['retreat_rejected'] or hold_rejected
            if post_projection_policy=='strict_actual_native_and_applied_segments':
                geometry_rejected=audit_post_projection_navmesh(projection,position,native_position,applied,bridge)
                rejected=rejected or geometry_rejected
                proof=projection['post_projection_navmesh']
                post_geometry_ticks+=1;post_geometry_rejections+=int(geometry_rejected)
                post_geometry_paths+=proof['calls']['path'];post_geometry_queries+=proof['calls']['query']
                post_geometry_reuse+=int(proof['applied_reused_native'])
            if (elapsed<=0 or abs(elapsed-horizons[0])>1e-6 or projection['final_rejected'] is not rejected
                    or math.dist(requested[:2],[p+v*elapsed for p,v in zip(position[:2],velocity)])>2e-6
                    or math.dist(applied,position if rejected else native_position)>2e-6
                    or math.dist(actual,applied)>2e-6):
                raise ValueError('Native motion projection differs from requested/applied motion')
            expected_command=[0.,0.] if rejected else components
            if math.dist(expected_command,command[:2])>2e-6:
                raise ValueError('Occlusion selected velocity differs from applied command')
            modified=math.dist(preferred,velocity)>1e-8
            if diagnostic.get('modified') is not modified:
                raise ValueError('Occlusion modified flag disagrees with actual velocities')
            if (state=='preferred_fully_clear' and (baseline!=1. or selected!=1. or modified
                    or diagnostic.get('selected_id')!='preferred' or evaluated!=1)
                    or state=='preferred_retained' and modified
                    or state in ('visibility_velocity_selected','feasible_velocity_selected') and not modified):
                raise ValueError('Occlusion state disagrees with retained LOS/selection')
            current_counter=_count(diagnostic.get('modified_decision_count'),'occlusion modification count')
            if current_counter!=modification_counter+int(modified):
                raise ValueError('Occlusion modification counter has unrecorded or missing decisions')
            modification_counter=current_counter;modified_ticks+=int(modified)
            if modified and baseline is not None and selected-baseline+1e-10<gain_limit:
                raise ValueError('Modified occlusion action did not meet minimum LOS gain')
            if type(diagnostic.get('too_close')) is not bool:
                raise ValueError('Missing occlusion retreat state')
            if diagnostic['too_close']:
                retreat_ticks+=1
                delta=[a-b for a,b in zip(target[:2],position[:2])]
                length=math.hypot(*delta)
                direction=[x/length for x in delta] if length>1e-8 else [0.,0.]
                approach=sum(x*y for x,y in zip(velocity,direction))
                requested_approach=sum(x*y for x,y in zip(preferred,direction))
                native_delta=[a-b for a,b in zip(native_position[:2],position[:2])]
                native_approach=sum(x*y for x,y in zip(native_delta,direction))
                native_moves=math.hypot(*native_delta)>1e-8
                expected_retreat_rejection=native_approach>1e-6 if length>1e-8 else native_moves
                recorded_native=_number(projection.get('native_target_approach_m'),'native projected target approach')
                recorded_applied=_number(projection.get('applied_target_approach_m'),'applied projected target approach')
                actual_delta=[a-b for a,b in zip(actual[:2],position[:2])]
                actual_approach=sum(x*y for x,y in zip(actual_delta,direction))
                max_command_approach=max(max_command_approach,approach)
                max_actual_approach=max(max_actual_approach,actual_approach)
                if (approach>min(0.,requested_approach)+1e-6 or actual_approach>1e-6
                        or (length<=1e-8 and math.hypot(*velocity)>1e-8)
                        or projection['retreat_rejected'] is not expected_retreat_rejection
                        or abs(recorded_native-native_approach)>2e-6
                        or abs(recorded_applied-actual_approach)>2e-6):
                    raise ValueError('Occlusion selected/projected retreat approaches target')
            elif (projection['retreat_rejected'] or projection.get('native_target_approach_m') is not None
                    or projection.get('applied_target_approach_m') is not None):
                raise ValueError('Motion projection recorded a retreat guard outside TOO_CLOSE')
            npc=diagnostic.get('npc_constraint')
            if not isinstance(npc,dict):
                raise ValueError('Missing retained native NPC constraint')
            obstacle_count=_count(npc.get('obstacle_count'),'occlusion NPC count')
            before=_number(npc.get('baseline_margin_m'),'baseline NPC margin')
            after=_number(npc.get('selected_margin_m'),'selected NPC margin')
            hold=npc.get('stationary_hold')
            if hold_record is not None:
                if (not isinstance(hold,dict) or _count(hold.get('obstacle_count'),'stationary NPC count')!=obstacle_count
                        or math.dist(_vector(hold.get('velocity_world_mps'),2,'stationary NPC velocity'),[0.,0.])>1e-12
                        or abs(_number(hold.get('minimum_predicted_margin_m'),'stationary NPC margin')-after)>1e-6
                        or _number(hold.get('horizon_seconds'),'stationary NPC horizon')<=0
                        or hold.get('closing') is not False or npc.get('selected_closing') is not False
                        or after<0.):
                    raise ValueError('Stationary hold has missing, unsafe or inconsistent actual NPC clearance')
                stationary_holds+=1
                _audit_stationary_npc_snapshot(hold,npc,config,manifest,position,preferred,decision)
            elif hold is not None and npc_policy is None:
                raise ValueError('Ordinary selection claimed stationary NPC fallback evidence')
            absolute_selected=False
            if npc_policy is not None:
                absolute_selected=_audit_candidate_npc_constraints(diagnostic,npc,config,manifest,decision,by_id)
            elif hold_attempted and hold_record is None:
                raise ValueError('Rejected hold lacks independently checked candidate evidence')
            if (type(npc.get('baseline_closing')) is not bool or type(npc.get('selected_closing')) is not bool
                    or (hold_record is None and not absolute_selected and after<before-1e-6)
                    or (absolute_selected and (after<0. or npc.get('selected_closing') is not False))
                    or (npc['selected_closing'] and not npc['baseline_closing'])):
                raise ValueError('Occlusion action worsened native NPC margin/closing constraint')
            if obstacle_count:
                npc_checked+=1
                minimum_npc_margin_delta=after-before if minimum_npc_margin_delta is None else min(minimum_npc_margin_delta,after-before)
            states[state]=states.get(state,0)+1
            selected_id=diagnostic.get('selected_id')
            if selected_id not in candidate_order:
                raise ValueError('Unknown occlusion velocity candidate')
            selected_ids[selected_id]=selected_ids.get(selected_id,0)+1
    if visible_ticks==0:
        raise ValueError('Occlusion configuration had no retained visible geometry evaluation')
    result=dict(passed=True,private_oracle_only=True,visible_substeps=visible_ticks,lost_substeps=lost_ticks,
                adaptive_horizon_substeps=adaptive_ticks,evaluated_horizon_window_counts=evaluated_window_counts,
                state_counts=states,selected_candidate_counts=selected_ids,geometry_callback_counts=calls_total,
                modified_substeps=modified_ticks,modified_decision_count=modification_counter,
                baseline_los=_distribution(baseline_values),selected_los=_distribution(selected_values),
                visibility_gain=_distribution(gains),baseline_unevaluated_substeps=baseline_missing,
                too_close_substeps=retreat_ticks,max_retreat_command_approach_mps=max_command_approach,
                max_retreat_actual_approach_m=max_actual_approach,npc_constrained_substeps=npc_checked,
                minimum_selected_npc_margin_delta_m=minimum_npc_margin_delta,
                stationary_hold_substeps=stationary_holds,
                known_blocked_hold_substeps=blocked_holds,known_blocked_hold_predicted_unsafe_substeps=blocked_holds_predicted_unsafe,
                geometry_errors=0,missing_visible_diagnostics=0,geometry_queries_during_visual_loss=0,
                boundary='Retained private pre-projection LOS/NPC diagnostics; not a renderer improvement or new benchmark score')
    if post_projection_policy=='strict_actual_native_and_applied_segments':
        result.update(post_projection_navmesh_substeps=post_geometry_ticks,
            post_projection_geometry_rejections=post_geometry_rejections,
            post_projection_geometry_callback_counts=dict(path=post_geometry_paths,query=post_geometry_queries))
        result['post_projection_geometry']=dict(policy=post_projection_policy,checked_substeps=post_geometry_ticks,
            geometry_rejected_substeps=post_geometry_rejections,reused_native_substeps=post_geometry_reuse,
            path_calls=post_geometry_paths,native_query_calls=post_geometry_queries)
    return result


def audit_oracle_route(rows, manifest):
    """Check route decisions and the native geometric evidence they used."""
    config=manifest.get('oracle_route_control')
    if config is None:
        return None
    from oracle_route_follow import ROUTE_FOLLOW_CONTROL, audit_route_record
    if config!=ROUTE_FOLLOW_CONTROL or not manifest.get('oracle_visual_guard'):
        raise ValueError('Route configuration/scope differs from frozen controller')
    states={};planner_calls=segments=closest_queries=visible_ticks=lost_ticks=0
    for row in rows[:-1]:
        for decision in row['oracle_visual_substeps']:
            route=decision.get('route_follow')
            if not decision['allow_navigation']:
                lost_ticks+=1
                if route is not None:
                    raise ValueError('Hidden target triggered route queries')
                continue
            visible_ticks+=1
            from oracle_visible_detour_audit import is_route_hold,audit_visible_detour
            if is_route_hold(decision):
                audit_visible_detour(decision,manifest)
                hold_mode=decision['visible_detour']['mode']
                states[hold_mode]=states.get(hold_mode,0)+1
                continue
            audit_route_record(route)
            if (route.get('configuration')!=config
                    or route.get('stage')!='before_native_smoothing_orca_and_projection'
                    or route.get('target_pose_source')!='fresh_observation_gated_privileged_pose_history'
                    or route.get('control_dt')!=decision['applied_dt']):
                raise ValueError('Route decision runtime binding differs')
            states[route['state']]=states.get(route['state'],0)+1
            inputs=route['inputs'];occlusion=decision['occlusion_avoidance']
            if inputs['allow_navigation'] is not True or inputs['too_close']!=occlusion['too_close']:
                raise ValueError('Route eligibility differs from actual visual/retreat decision')
            geometry=route.get('navmesh_geometry')
            if geometry!=occlusion['navmesh_geometry']:
                raise ValueError('Route changed the original robot geometry thresholds')
            queries=route['queries'];raw=route.get('strict_geometry_records')
            native=route.get('native_route_queries')
            if not isinstance(raw,list) or len(raw)!=len(queries) or not isinstance(native,list):
                raise ValueError('Missing native route geometry evidence')
            for query,record in zip(queries,raw):
                valid,count=_audit_strict_path_record(record,query['start_position_world'],
                    query['end_position_world'],geometry,'route '+query['kind'])
                if valid!=query['valid']:
                    raise ValueError('Route Boolean differs from native query result')
                segments+=1;closest_queries+=count
            if len(native)!=int(route['planner_called']):
                raise ValueError('Native route planner calls differ')
            if inputs['too_close'] or inputs['motion_type']!='omnidirectional':
                if queries or native:
                    raise ValueError('Retreat/unsupported route attempted geometry')
                continue
            for route_key,occlusion_key in (('current_position_world','current_position_world'),
                    ('observed_target_position_world','observed_target_position_world'),
                    ('forward_world','forward_world'),('left_world','left_world')):
                if math.dist(inputs[route_key],occlusion[occlusion_key])>2e-6:
                    raise ValueError('Route input differs from the same actual control tick')
            if (inputs['forward_limit_mps']!=occlusion['forward_limit_mps']
                    or inputs['lateral_limit_mps']!=occlusion['lateral_limit_mps']):
                raise ValueError('Route body velocity limits differ')
            for query in native:
                if (query.get('start')!=inputs['current_position_world']
                        or query.get('end')!=inputs['observed_target_position_world']
                        or query.get('agent_radius_m')!=geometry['agent_radius_m']
                        or query.get('agent_height_m')!=.5
                        or query.get('points')!=route['native_path_points_world']):
                    raise ValueError('Native route result/input/radius binding differs')
                projections=query.get('endpoint_projections')
                if not isinstance(projections,list) or len(projections)!=2:
                    raise ValueError('Missing shortest-path endpoint projections')
                available=[];snaps=[]
                for projection,point in zip(projections,(query['start'],query['end'])):
                    if (projection.get('requested')!=point or projection.get('native_query_calls')!=1
                            or projection.get('limit_m')!=geometry['endpoint_snap_m']):
                        raise ValueError('Route endpoint projection parameters differ')
                    closest=projection.get('closest');available.append(closest is not None)
                    snap=None if closest is None else math.dist(_vector(closest,3,'route endpoint')[:2],point[:2])
                    if (snap is None and projection.get('xy_snap_m') is not None) or (snap is not None and abs(snap-_number(projection.get('xy_snap_m'),'route endpoint snap'))>1e-8):
                        raise ValueError('Route endpoint projection result differs')
                    snaps.append(snap);closest_queries+=1
                eligible=all(available) and all(snap<=geometry['endpoint_snap_m'] for snap in snaps)
                if query.get('shortest_path_called') is not eligible:
                    raise ValueError('Shortest path query without eligible endpoints')
                status=('endpoint_unavailable' if not all(available) else
                    'endpoint_snap_rejected' if not eligible else
                    'no_path' if query.get('points') is None else 'returned')
                if query.get('status')!=status:
                    raise ValueError('Native path status differs from actual endpoint evidence')
                if eligible:
                    if (query.get('projected_start')!=projections[0]['closest']
                            or query.get('projected_end')!=projections[1]['closest']):
                        raise ValueError('Shortest path did not consume projected endpoints')
                    planner_calls+=1
    return dict(passed=True,visible_control_ticks=visible_ticks,visual_loss_ticks=lost_ticks,
        states=states,native_planner_calls=planner_calls,strict_segments=segments,
        closest_point_queries=closest_queries,
        boundary='Verified raw planning evidence and pure replay; actual downstream motion audited separately; no continuous mesh or policy success claim')


def audit_oracle_route_progress(rows,manifest):
    """Bind every native progress hook to the current visible route and tick."""
    config=manifest.get('oracle_route_progress_control')
    if config is None:
        return None
    from oracle_route_progress import ROUTE_PROGRESS_CONTROL,audit_progress_record
    if (config!=ROUTE_PROGRESS_CONTROL or not manifest.get('oracle_visual_guard')
            or not manifest.get('oracle_occlusion_aware') or manifest.get('oracle_route_control') is None):
        raise ValueError('Native route-progress policy/scope differs')
    total=overrides=modified=visible=lost=0
    states={};last_generation=0
    for row in rows[:-1]:
        for decision in row['oracle_visual_substeps']:
            calls=decision.get('route_progress_calls')
            if not isinstance(calls,list):
                raise ValueError('Missing per-tick native route-progress call list')
            route=decision.get('route_follow')
            if not decision['allow_navigation']:
                lost+=1
                if calls or route is not None:
                    raise ValueError('Visual loss invoked native route progress')
                continue
            visible+=1
            token=route.get('route_token') if isinstance(route,dict) else None
            if (not isinstance(token,dict) or set(token)!={'generation','control_world_time','observation_frame'}
                    or type(token.get('generation')) is not int or token['generation']<=last_generation
                    or token['control_world_time']!=decision['applied_world_time']
                    or token['observation_frame']!=decision['observation_frame']):
                raise ValueError('Route token is missing, reused or from another control tick')
            last_generation=token['generation']
            occlusion=decision['occlusion_avoidance']
            for index,call in enumerate(calls):
                if (not isinstance(call,dict) or type(call.get('call_index')) is not int or call['call_index']!=index
                        or call.get('configuration')!=config or call.get('allow_navigation') is not True
                        or call.get('too_close')!=occlusion['too_close']
                        or call.get('motion_type')!=route['inputs']['motion_type']
                        or call.get('control_world_time')!=decision['applied_world_time']
                        or call.get('observation_frame')!=decision['observation_frame']
                        or math.dist(_vector(call.get('current_xy'),2,'native progress current'),
                                     occlusion['current_position_world'][:2])>2e-6):
                    raise ValueError('Native progress call is not bound to the actual control tick')
                result=audit_progress_record(call,route)
                states[result['state']]=states.get(result['state'],0)+1
                total+=1;overrides+=int(result['state']=='current_verified_route_direction')
                modified+=int(result['modified'])
    return dict(passed=True,visible_control_ticks=visible,visual_loss_ticks=lost,
        native_progress_calls=total,verified_route_direction_calls=overrides,
        actually_changed_direction_calls=modified,states=states,
        boundary='Same-tick route progress preference verified; native NPC safety/scoring, visibility and actual motion audited separately; no sole-cause or task-success claim')


def audit_tracking_review(rows, manifest):
    result = {}
    if manifest.get('observed_human_motion') is not None:
        from observed_human_motion import audit_observed_human_motion
        result['observed_human_motion'] = audit_observed_human_motion(rows,manifest,_audit_strict_path_record)
    if (manifest.get('authored_human_spawn') is not None
            or manifest.get('authored_human_spawn_pre_motion') is not None
            or manifest.get('authored_human_spawn_heading_convention') is not None):
        result['authored_human_spawn'] = audit_authored_human_spawn(rows,manifest)
    if manifest.get('third_person_camera') in ('continuous_group_scene_query','fixed_world_scene_query'):
        fixed = manifest.get('third_person_camera') == 'fixed_world_scene_query'
        if fixed:
            pose = manifest['fixed_inspection_camera']
            for row in rows:
                camera = row['observer_camera']
                if (math.dist(camera['eye'],pose['eye_world'])>1e-10
                        or math.dist(camera['focus_world'],pose['look_world'])>1e-10
                        or camera['horizontal_fov_degrees'] != pose['hfov_degrees']):
                    raise ValueError('Fixed observer eye/look/FOV changed during episode')
        max_position = max_rotation = 0.
        for previous, current in zip(rows, rows[1:]):
            dt = current['timestamp']-previous['timestamp']
            a,b = previous['observer_camera'],current['observer_camera']
            position_rate = math.dist(a['eye'],b['eye'])/dt
            before,after = _basis(a),_basis(b)
            trace = sum(sum(x*y for x,y in zip(v,w)) for v,w in zip(before,after))
            rotation_rate = math.degrees(math.acos(max(-1.,min(1.,(trace-1)/2))))/dt
            if fixed:
                # Exact immutable eye/look/FOV checks above establish zero
                # motion; avoid acos roundoff between identical orientations.
                rotation_rate = 0.
            if position_rate > 2.+1e-6 or rotation_rate > 35.+1e-5:
                raise ValueError('Third camera pose exceeded continuous motion limits')
            if manifest.get('observer_travel_geometry_check'):
                if not b.get('camera_travel_geometry_check'):
                    raise ValueError('Missing observer travel geometry check')
                if b['camera_path_blocked'] and math.dist(a['eye'],b['eye']) > 1e-7:
                    raise ValueError('Observer moved despite a blocked travel probe')
            max_position=max(max_position,position_rate);max_rotation=max(max_rotation,rotation_rate)
        result['camera_continuity'] = dict(passed=True,max_position_rate_mps=max_position,
            max_world_orientation_rate_deg_s=max_rotation,position_limit_mps=0. if fixed else 2.,orientation_limit_deg_s=0. if fixed else 35.,
            blocked_frames=sum(r['observer_camera']['selected_blocked_rays']>0 for r in rows),
            path_hold_frames=sum(r['observer_camera'].get('camera_path_blocked',False) for r in rows),
            approximate_framing_failed_frames=sum(not r['observer_camera']['framing_fits'] for r in rows))
        if fixed:
            result['camera_continuity']['fixed_world_pose_verified'] = True
    if manifest.get('oracle_visual_guard'):
        width,height=manifest['rgb_width'],manifest['rgb_height']
        gate=OracleVisualGate(hfov_degrees=manifest['rgb_hfov_degrees'],search_yaw_rps=(manifest.get('oracle_visual_control') or {}).get('search_yaw_rps',.6))
        search_substeps=0;largest_search_xy=0.;search_observations=[]
        visual_loss_substeps=memory_substeps=0;largest_memory_xy=0.
        for index,row in enumerate(rows):
            visual=target_visibility(row['visible_pixels'],width,height)
            following=bool(visual['following_facing'] and 1<=row['distance_m']<=3 and row['bearing_rad']<=math.pi/6)
            if following != row['following'] or visual != row['target_visual_eligibility']:
                raise ValueError('Following label does not match target mask area/distance/bearing')
            if index == len(rows)-1:
                continue
            substeps=row.get('oracle_visual_substeps',[])
            if len(substeps) != manifest['decimation']:
                raise ValueError('Missing per-physics-step oracle visual decisions')
            previous_position=row['oracle_position_before_action']
            for decision in substeps:
                if decision['observation_frame'] != row['step'] or not math.isfinite(decision['applied_world_time']):
                    raise ValueError('Oracle used another observation frame')
                bbox=row['bbox_xyxy'];center=None if bbox is None else .5*(bbox[0]+bbox[2])/width
                snapshot=dict(frame=row['step'],world_time=decision['observation_world_time'],
                              width=width,height=height,visible_pixels=row['visible_pixels'],center_x=center)
                expected=gate.decide(snapshot,decision['applied_world_time'])
                if any(expected.get(key) != decision.get(key) for key in ('allow_navigation','reason','observation_age_s')):
                    raise ValueError('Oracle visual decision disagrees with retained RGB mask/time')
                if not _same_computed_yaw(decision.get('image_yaw_error_rad'),expected.get('image_yaw_error_rad')):
                    raise ValueError('Oracle image yaw differs from retained RGB mask center')
                if not decision['allow_navigation']:
                    visual_loss_substeps+=1
                    delta=math.dist(previous_position[:2],decision['robot_position'][:2])
                    if decision['target_pose_queries'] != 0:
                        raise ValueError('Oracle queried hidden target during visual loss')
                    if manifest.get('oracle_memory_control') is None and (delta>1e-7 or any(abs(v)>1e-7 for v in decision['command'][:2])):
                        raise ValueError('Oracle moved in XY during disabled-memory visual loss')
                    memory_moved=(manifest.get('oracle_memory_control') is not None
                                  and (decision.get('memory_recovery') or {}).get('state')=='memory_motion_applied')
                    if memory_moved:
                        memory_substeps+=1;largest_memory_xy=max(largest_memory_xy,delta)
                    else:
                        search_substeps+=1;search_observations.append(index)
                        largest_search_xy=max(largest_search_xy,delta)
                        if delta>1e-7 or any(abs(v)>1e-7 for v in decision['command'][:2]):
                            raise ValueError('Pure visual search moved in XY')
                    if (abs(decision['search_yaw_rps']-expected['search_yaw_rps'])>1e-6
                            or (not memory_moved and abs(decision['command'][2]-expected['search_yaw_rps'])>1e-6)):
                        raise ValueError('Search yaw does not match the last observed pixel side and manifest speed')
                previous_position=decision['robot_position']
        result['oracle_visibility'] = dict(passed=True,search_substeps=search_substeps,
            search_observation_indices=sorted(set(search_observations)),max_search_xy_displacement_m=largest_search_xy,
            hidden_target_pose_queries_during_search=0,
            following_labels_verified=True,privileged_navigation_when_observable=True,
            boundary='Visibility constrained GT oracle, not an RGB-only trained policy')
        if manifest.get('oracle_memory_control') is not None:
            result['oracle_visibility'].update(visual_loss_substeps=visual_loss_substeps,
                memory_motion_substeps=memory_substeps,max_memory_xy_displacement_m=largest_memory_xy,
                hidden_target_pose_queries_during_all_visual_loss=0,
                search_field_scope='pure_stationary_SEARCH_excludes_MEMORY')
    if manifest.get('oracle_occlusion_aware'):
        result['oracle_occlusion'] = audit_oracle_occlusion(rows,manifest)
    if manifest.get('oracle_visible_detour_control') is not None:
        from oracle_visible_detour_audit import audit_visible_detour_rows
        result['oracle_visible_detour']=audit_visible_detour_rows(rows,manifest)
    if manifest.get('oracle_route_control') is not None:
        result['oracle_route'] = audit_oracle_route(rows,manifest)
    if manifest.get('oracle_route_progress_control') is not None:
        result['oracle_route_progress'] = audit_oracle_route_progress(rows,manifest)
    from oracle_memory_audit import audit_oracle_memory
    if manifest.get('oracle_viewpoint_control') is not None:
        from oracle_viewpoint import audit_rows
        result['oracle_viewpoint']=audit_rows(rows,manifest)
    memory_result=audit_oracle_memory(rows,manifest)
    if memory_result is not None:result['oracle_memory']=memory_result
    return result
