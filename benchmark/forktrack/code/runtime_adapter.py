"""Isolated diagnostic root control; native bones/commands remain observable.

This replaces native AG root displacement. It is not an unchanged native replay,
an RGB recording, or a certificate for intermediate physics-step body motion.
"""
import copy
import hashlib
import json
import math

from kinematic_root_core import CanonicalRoot
from ag_readback import describe,decode_walk,decode_action,decode_path_points

MODE='kinematic_native_curve_root_previous_walk_2p5_mps_startup_only_previous_graph_forward_post_app_positive_dt_graph_then_canonical_ag_usd_default_current_state'
GRAPH_BUDGET_POLICY='min_previous_walk_2p5_budget_and_previous_consecutive_same_command_graph_positive_forward'
STARTUP_GRAPH_POLICY='cap_until_first_previous_walk_exactly_one_per_native_goto_then_release_permanently'
POSE_EPSILON=1e-4
LOCAL_ABS_EPSILON=1e-6
LOCAL_REL_EPSILON=8*2**-23
LOCAL_ROTATION_EPSILON=1e-5
_RUNTIME=None
_REGISTERED={}


def _number(value,label):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError('Nonfinite or unknown '+label)
    return float(value)


def _vector(value,size,label):
    if not isinstance(value,(list,tuple)) or len(value)!=size:
        raise ValueError('Invalid '+label)
    result=[_number(v,label) for v in value]
    if size==4 and abs(math.sqrt(sum(v*v for v in result))-1)>1e-3:
        raise ValueError('Nonunit '+label)
    return result


def _yaw(q):
    x,y,z,w=_vector(q,4,'quaternion')
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))


def _pose_error(position,quaternion,desired_position,desired_quaternion):
    p=_vector(position,3,'actual xyz');q=_vector(quaternion,4,'actual quaternion')
    expected=_vector(desired_quaternion,4,'expected quaternion')
    # q and -q represent the same orientation.
    normalizer=math.sqrt(sum(v*v for v in q)*sum(v*v for v in expected))
    dot=min(1.,max(0.,abs(sum(a*b for a,b in zip(q,expected)))/normalizer))
    return dict(position_m=math.dist(p,desired_position),rotation_rad=2*math.acos(dot))


class JointReadbackError(ValueError):
    def __init__(self,message,evidence):
        super().__init__(message);self.evidence=copy.deepcopy(evidence)


def _joint_quaternion(raw,index):
    """Keep raw blend output; only angular arithmetic uses a normalized copy."""
    values=[];norm=None
    try:
        values=list(raw)
        if len(values)!=4:raise ValueError('Joint quaternion must have four components')
        if all(isinstance(v,(int,float)) and not isinstance(v,bool) for v in values):
            norm=math.hypot(*values)
        values=[_number(v,'joint quaternion component') for v in values]
        if not math.isfinite(norm) or norm<=0:raise ValueError('Joint quaternion norm must be finite and nonzero')
        return values,norm
    except Exception as error:
        safe=[repr(v) if not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) else v for v in values]
        raise JointReadbackError(str(error),dict(joint_index=index,raw_quaternion_xyzw=safe,
            raw_norm=norm if norm is not None and math.isfinite(norm) else None,
            raw_norm_repr=None if norm is None else repr(norm))) from error


def _joint_rotation_state(state):
    count=state['joint_count'];rotations=state['rotations_xyzw']
    if type(count) is not int or count<=0 or len(rotations)!=count:
        raise ValueError('Complete joint rotation count missing')
    decoded=[_joint_quaternion(q,i) for i,q in enumerate(rotations)]
    norms=[n for _,n in decoded]
    if state.get('rotation_norms')!=norms:
        raise ValueError('Recorded raw joint quaternion norms differ from independent recomputation')
    return decoded


class NativePoseIO:
    def _character(self,behavior):
        character=getattr(behavior,'character',None)
        if character is None:
            # The first native callback has not called init_character yet.
            # Resolve the same existing AG actor verified by pre_motion,
            # without assigning native state or bypassing native initialization.
            import omni.anim.graph.core as ag
            character=ag.get_character(str(behavior.prim_path))
        if character is None:raise RuntimeError('Actual pre-motion AG actor unavailable')
        return character

    def read_ag(self,behavior):
        from omni.anim.people.scripts.utils import Utils
        p,q=Utils.get_character_transform(self._character(behavior))
        return dict(position_world=[float(p[i]) for i in range(3)],
                    quaternion_xyzw=[float(q[i]) for i in range(4)])

    def write_ag(self,behavior,position,quaternion):
        import carb
        # These are the same pinned native types used by Command.rotate.
        self._character(behavior).set_world_transform(carb.Float3(*position),carb.Float4(*quaternion))

    def read_usd(self,behavior,timeline):
        import omni.usd
        from usd_root_publication import read_world_pose
        stage=omni.usd.get_context().get_stage()
        timecode=float(timeline.get_current_time())*float(stage.GetTimeCodesPerSecond())
        return read_world_pose(stage,str(behavior.prim_path),timecode)

    def publish_usd_root(self,behavior,position,quaternion,timeline):
        import omni.usd
        from usd_root_publication import UsdRootPublisher
        stage=omni.usd.get_context().get_stage()
        stage_identity=(stage.GetRootLayer().identifier,stage.GetSessionLayer().identifier)
        if not hasattr(self,'_root_publisher'):
            self._root_publisher=UsdRootPublisher(stage)
            self._root_publisher_stage_identity=stage_identity
        elif self._root_publisher_stage_identity!=stage_identity:
            raise RuntimeError('USD stage changed during canonical root publication')
        timecode=float(timeline.get_current_time())*float(stage.GetTimeCodesPerSecond())
        return self._root_publisher.publish(str(behavior.prim_path),position,quaternion,timecode)

    def read_evaluation_state(self,behavior):
        character=self._character(behavior)
        count=character.get_joint_count()
        if type(count) is not int or count<=0:raise ValueError('Unknown or empty native joint count')
        mode='no_args_return';overload_error=None
        try:result=character.get_joint_local_transforms()
        except TypeError as error:
            # Both overloads are public API. No other exception/shape retries.
            import omni.anim.graph.core as ag
            positions=ag.vector_float3();rotations=ag.vector_float4()
            character.get_joint_local_transforms(positions,rotations)
            result=(positions,rotations);mode='inplace_after_typeerror';overload_error=str(error)
        if not isinstance(result,(tuple,list)) or len(result)!=2:raise ValueError('Unknown joint-local return structure')
        positions,rotations=result
        if len(positions)!=count or len(rotations)!=count:raise ValueError('Complete joint-local arrays/count mismatch')
        result=dict(joint_count=count,positions_native_local_units=[],rotations_xyzw=[],rotation_norms=[],
            getter_mode=mode,overload_typeerror=overload_error,variables={},
            joint_quaternion_readback='raw_finite_nonzero_no_unit_assumption')
        try:
            # Copy every raw array before validating, so failure retains the
            # actual offending joint and the other returned native values.
            raw_positions=[[v[i] for i in range(len(v))] for v in positions]
            raw_rotations=[[v[i] for i in range(len(v))] for v in rotations]
            for index,raw in enumerate(raw_positions):
                result['positions_native_local_units'].append(_vector(raw,3,'joint-local position'))
            for index,raw in enumerate(raw_rotations):
                values,norm=_joint_quaternion(raw,index)
                result['rotations_xyzw'].append(values);result['rotation_norms'].append(norm)
        except Exception as error:
            def safe(value):
                if isinstance(value,(list,tuple)):return [safe(v) for v in value]
                if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):return value
                return repr(value)
            result['raw_positions_on_error']=safe(locals().get('raw_positions',[]))
            result['raw_rotations_on_error']=safe(locals().get('raw_rotations',[]))
            result['joint_readback_error']=dict(getattr(error,'evidence',{}),error=type(error).__name__+': '+str(error))
            raise JointReadbackError(str(error),result) from error
        for field,decoder in (('Walk',decode_walk),('Action',decode_action),('PathPoints',decode_path_points)):
            raw=character.get_variable(field);value,normalization=decoder(raw);description=describe(raw)
            result['variables'][field]=dict(value=value,normalization=normalization,
                raw_type=description['raw_type'],raw_length=description.get('raw_length'),raw_description=description)
        return result

    def one_positive_dt_evaluate(self,behavior,dt):
        # Explicit manual graph time, separate from native queue/World time.
        self._character(behavior).update(dt)


def _compare_numeric_arrays(left,right):
    if len(left)!=len(right):raise ValueError('Numeric array count changed during graph evaluation')
    maximum=threshold_at_max=0.;within=True
    for a,b in zip(left,right):
        if len(a)!=len(b):raise ValueError('Numeric vector shape changed during graph evaluation')
        for x,y in zip(a,b):
            difference=abs(x-y);threshold=LOCAL_ABS_EPSILON+LOCAL_REL_EPSILON*max(abs(x),abs(y))
            if difference>=maximum:maximum,threshold_at_max=difference,threshold
            if difference>threshold:within=False
    return dict(max_raw_abs_difference=maximum,tolerance_at_max_difference=threshold_at_max,
                absolute_tolerance=LOCAL_ABS_EPSILON,relative_tolerance=LOCAL_REL_EPSILON,
                within_numeric_tolerance=within)


def _compare_evaluation_states(before,after):
    if before['joint_count']!=after['joint_count']:raise ValueError('Joint count changed during graph evaluation')
    positions=_compare_numeric_arrays(before['positions_native_local_units'],after['positions_native_local_units'])
    left=_joint_rotation_state(before);right=_joint_rotation_state(after)
    rotations=[]
    for (a,anorm),(b,bnorm) in zip(left,right):
        dot=min(1.,max(0.,abs(sum((x/anorm)*(y/bnorm) for x,y in zip(a,b)))))
        rotations.append(2*math.acos(dot))
    norms=_compare_numeric_arrays([[n] for _,n in left],[[n] for _,n in right])
    if len(rotations)!=before['joint_count']:raise ValueError('Joint local rotation count changed')
    variables={}
    for field in ('Walk','Action','PathPoints'):
        a,b=before['variables'][field],after['variables'][field]
        if any(a[k]!=b[k] for k in ('raw_type','raw_length','normalization')):
            raise ValueError(field+' readback type/structure changed during graph evaluation')
        if field=='Action':
            if a['value']!=b['value']:raise ValueError('Action changed during graph evaluation')
            variables[field]=dict(unchanged=True,known_unavailable_empty=a['value'] is None)
        elif field=='PathPoints' and (a['value'] is None or b['value'] is None):
            if a['value'] is not None or b['value'] is not None:raise ValueError('PathPoints uninitialized state changed')
            variables[field]=dict(unchanged=True,known_uninitialized_none=True)
        else:
            left=[[a['value']]] if field=='Walk' else a['value']
            right=[[b['value']]] if field=='Walk' else b['value']
            variables[field]=_compare_numeric_arrays(left,right)
            if not variables[field]['within_numeric_tolerance']:
                raise ValueError(field+' changed during graph evaluation')
    return dict(joint_count_unchanged=True,position_units='native_local_units',positions=positions,
        rotation_norms=norms,joint_quaternion_angle_basis='each_raw_quaternion_divided_by_its_own_norm_for_comparison_only',
        max_joint_rotation_error_rad=max(rotations),joint_rotation_tolerance_rad=LOCAL_ROTATION_EPSILON,
        bone_pose_changes_diagnostic_only=True,
        bones_changed_beyond_numeric_tolerance=not positions['within_numeric_tolerance'] or not norms['within_numeric_tolerance'] or max(rotations)>LOCAL_ROTATION_EPSILON,
        internal_clip_phase_invariance_verified=False,
        variables=variables,repr_or_python_object_identity_compared=False)


class KinematicRootRuntime:
    def __init__(self,world,timeline,settings,initial,geometry,snapshot,emit,*,counts_getter,pose_io=None):
        if not initial or not callable(snapshot) or not callable(emit):
            raise ValueError('Complete actual initial actor evidence and observers required')
        self.world=world;self.timeline=timeline;self.settings=settings
        self.geometry=geometry;self.snapshot=snapshot;self.emit=emit
        if not callable(counts_getter):raise ValueError('Actual physics/native counters getter required')
        self.counts_getter=counts_getter;self._graph_evaluation_active=False
        self._app_return_observation_index=0;self._app_return_observations={}
        self.pose_io=NativePoseIO() if pose_io is None else pose_io
        config=geometry.configuration()
        if (config.get('query_mode')!='strict_direct_query_closest_point'
                or config.get('agent_radius_m')!=.25 or config.get('max_navmesh_snap_m')!=.25
                or config.get('endpoint_snap_m')!=.05):
            raise ValueError('Original strict .25m human geometry settings required')
        now=self._time();self.actors={};self.behaviors={};self.failure=None
        for name,r in initial.items():
            key=r['skel_path']
            if not isinstance(key,str) or not key or key in self.actors:
                raise ValueError('Initial actor identities must be unique')
            position=_vector(r['ag_position'],3,'actual initial xyz')
            quaternion=_vector(r['ag_quaternion_xyzw'],4,'actual initial quaternion')
            heading=_yaw(quaternion)-math.pi/2
            self.actors[key]=dict(name=name,core=CanonicalRoot(position,heading,now,speed_mps=2.5),
                time=now,last_applied_position=position,last_applied_quaternion=quaternion,
                last_canonical_position=position,
                command_object=None,command_token=None,path_sha256=None,command_sequence=0,
                last_computed_time=None,advance_computations=0,hold_computations=0,
                positive_evaluation_time=None,positive_evaluation_evidence=None,
                positive_evaluation_command=None,positive_evaluation_event_sequence=None,last_graph_budget=None,
                startup_command=None,startup_released=False,startup_release_world_time=None,last_startup_phase=None,
                graph_epoch_world_time=now,graph_origin_world_time=now,graph_call_count=0,graph_delta_sum=0.)

    def _time(self):return _number(self.world.current_time,'actual world clock')

    def register(self,behavior):
        key=str(behavior.prim_path)
        if key not in self.actors:raise ValueError('Unexpected root-controlled actor '+key)
        if key in self.behaviors and self.behaviors[key] is not behavior:
            raise ValueError('Root actor behavior identity changed '+key)
        self.behaviors[key]=behavior

    def configuration(self):
        return dict(mode=MODE,target_root_speed_mps=2.5,walk_multiplier='previous actual decoded AG Walk',
            graph_forward_budget_policy=GRAPH_BUDGET_POLICY,graph_forward_budget_lag_ticks=1,
            graph_forward_budget_application_policy=STARTUP_GRAPH_POLICY,
            graph_forward_budget_release_walk=1.,graph_forward_budget_reenter_same_command=False,
            graph_forward_budget_first_or_changed_command_m=0.,
            graph_forward_budget_axis='previous_graph_before_native_model_minus_Y',
            graph_forward_budget_new_time_or_speed_scale=False,
            expected_actor_paths=sorted(self.actors),geometry=self.geometry.configuration(),
            post_write_pose_tolerance_m=POSE_EPSILON,post_write_rotation_tolerance_rad=POSE_EPSILON,
            native_actions_walk_and_queue_retained=True,native_root_delta_discarded=True,
            native_bone_graph_re_evaluated=True,bone_outputs_unchanged_claimed=False,
            internal_clip_phase_invariance_verified=False,
            new_observed_history=True,post_app_missing_cache='fail_without_advance',
            computation_counts={key:dict(advance=r['advance_computations'],hold=r['hold_computations']) for key,r in self.actors.items()},
            synchronization_variant='app_return;positive_dt_graph;canonical_AG_setter;explicit_session_USD_root;AG_USD_strict',
            animation_evaluation_policy_changed=True,
            positive_dt_graph_evaluation_explicit=True,
            positive_graph_delta_source='bound_actual_app_clock_now_minus_previous',
            explicit_graph_call_once_per_actor_world_time=True,internal_graph_phase_single_advance_verified=False,joint_local_position_units='native_local_units',
            joint_quaternion_readback='raw_finite_nonzero_no_unit_assumption',
            joint_quaternion_norms_recorded=True,joint_quaternion_values_normalized_or_written=False,
            joint_quaternion_angle_basis='each_raw_quaternion_divided_by_its_own_norm_for_comparison_only',
            usd_root_publication_explicit=True,usd_publication_layer='session',
            usd_correction_time_policy='single_default_current_state_no_usd_history_replay',
            usd_historical_replay_supported=False,
            usd_publication_policy='absolute_named_correction_after_last_reset_before_original_effective_ops',
            usd_original_ops_preserved=True,usd_supported_stretch='positive_non_sheared_world_polar_factor',
            usd_rotation_readback='actual_fresh_world_matrix_supported_polar_rotation',
            joint_local_abs_tolerance=LOCAL_ABS_EPSILON,joint_local_rel_tolerance=LOCAL_REL_EPSILON,
            joint_local_rotation_tolerance_rad=LOCAL_ROTATION_EPSILON,
            boundary='Controlled actual root observations only; original raw physics/native states retained, not every physics-step safety or rendered-pixel certification')

    def _actual_counters(self):
        counts=self.counts_getter()
        keys={'physics_callback_count','physics_callback_delta_sum','native_callback_sequence_count'}
        if not isinstance(counts,dict) or set(counts)!=keys:raise ValueError('Actual physics/native counters missing or unknown')
        for key in ('physics_callback_count','native_callback_sequence_count'):
            if type(counts[key]) is not int or counts[key]<0:raise ValueError('Invalid actual callback count')
        total=_number(counts['physics_callback_delta_sum'],'actual physics delta sum')
        if total<0:raise ValueError('Negative actual physics delta sum')
        return dict(counts,world_time=self._time(),timeline_seconds=_number(self.timeline.get_current_time(),'actual timeline clock'))

    def observe_app_return(self,clock_record):
        """Only read at the app-return edge, before any post-app root write."""
        self._app_return_observation_index+=1
        for path in sorted(self.actors):
            behavior=self.behaviors.get(path)
            record=dict(phase='app_return_before_post_ag_setter_and_manual_graph',
                app_update_index=self._app_return_observation_index,skel_path=path,
                clock_record=copy.deepcopy(clock_record),errors={},ag_actual=None,usd_actual=None,
                evaluation_state=None,counters=None,play_simulations_setting=None,
                first_manual_evaluation_still_pending=self.actors[path]['positive_evaluation_time'] is None,
                observed_world_time=self._time(),observed_timeline_seconds=self.timeline.get_current_time())
            readers=dict(ag_actual=lambda:self.pose_io.read_ag(behavior),
                usd_actual=lambda:self.pose_io.read_usd(behavior,self.timeline),
                evaluation_state=lambda:self.pose_io.read_evaluation_state(behavior),
                counters=self._actual_counters,
                play_simulations_setting=lambda:self.settings.get('/app/player/playSimulations'))
            for key,read in readers.items():
                value=None
                try:
                    value=read();json.dumps(value,allow_nan=False);record[key]=value
                except Exception as error:
                    record[key]=copy.deepcopy(getattr(error,'evidence',None))
                    record['errors'][key]=dict(error=type(error).__name__+': '+str(error),
                        raw_repr=repr(value))
            # Read failures are recorded, not a new controller gate; the old
            # original geometry and declared graph/publication guards determine outcome.
            record['event_sequence']=self.emit('app_return_observation',**record)
            self._app_return_observations[path]=record

    def _one_positive_graph_evaluation(self,actor,b,now,record):
        if actor['positive_evaluation_time']==now:
            if actor['positive_evaluation_evidence'] is None:
                raise RuntimeError('Previous explicit graph call failed; it cannot be retried')
            record.update(positive_dt_evaluation_reused=True,
                positive_dt_evaluation=copy.deepcopy(actor['positive_evaluation_evidence']))
            return
        observation=self._app_return_observations.get(str(b.prim_path),{})
        evidence=dict(delta_time_seconds=None,attempted=False,returned=False,before=None,after=None,
            ag_before=None,ag_after=None,usd_before=None,usd_after=None,
            counters_before=None,counters_after=None,invariants=None,verified=False,
            app_return_observation_event_sequence=observation.get('event_sequence'),
            app_clock_record=copy.deepcopy(observation.get('clock_record')),
            first_manual_evaluation_for_actor=actor['positive_evaluation_time'] is None,
            previous_graph_epoch_world_time=actor['graph_epoch_world_time'],
            graph_origin_world_time=actor['graph_origin_world_time'],
            internal_clip_phase_single_advance_verified=False)
        record['positive_dt_evaluation']=evidence;record['positive_dt_evaluation_reused']=False
        if not observation or observation.get('errors'):
            raise RuntimeError('Positive graph evaluation lacks complete actual app-return evidence')
        clock=observation['clock_record']
        previous=_number(clock['previous'],'previous actual app World time')
        clock_now=_number(clock['now'],'current actual app World time')
        timeline_now=_number(clock['kit_timeline'],'current actual app Timeline time')
        timeline_previous=_number(clock['previous_timeline'],'previous actual app Timeline time')
        dt=clock_now-previous;evidence['delta_time_seconds']=dt
        if (dt<=0 or abs(dt-.025)>1e-6 or clock_now!=now
                or observation['observed_world_time']!=now
                or abs(previous-actor['graph_epoch_world_time'])>1e-9
                or observation['app_update_index']!=actor['graph_call_count']+1
                or abs((timeline_now-timeline_previous)-dt)>1e-6):
            raise RuntimeError('Positive graph delta does not bind the current app interval and independent graph epoch')
        evidence['before']=self._read_evaluation_state(b,evidence,'before')
        evidence['app_return_to_graph_invariants']=_compare_evaluation_states(
            observation['evaluation_state'],evidence['before'])
        if evidence['app_return_to_graph_invariants']['bones_changed_beyond_numeric_tolerance']:
            raise RuntimeError('App-return bone output changed before the explicit graph call')
        evidence['ag_before']=self.pose_io.read_ag(b);evidence['usd_before']=self.pose_io.read_usd(b,self.timeline)
        evidence['counters_before']=self._actual_counters()
        if (evidence['counters_before']['world_time']!=now
                or abs(evidence['counters_before']['timeline_seconds']-timeline_now)>1e-9):
            raise RuntimeError('Actual graph-call clock differs from the observed app-return clock')
        command_before=getattr(b,'current_command',None)
        command_fields=lambda command:dict(name=command.get_command_name() if command is not None else None,
            parameters=list(getattr(command,'command',[])),goto_index=getattr(command,'goto_index',None),
            startup_frame_counter=getattr(command,'_startup_frame_counter',None),
            actual_walk_speed=getattr(command,'actual_walk_speed',None),
            desired_walk_speed=getattr(command,'desired_walk_speed',None))
        evidence['native_command_before']=command_fields(command_before)
        evidence['native_command_object_id']=None if command_before is None else id(command_before)
        actor['positive_evaluation_time']=now;actor['graph_call_count']+=1
        actor['graph_delta_sum']=math.fsum((actor['graph_delta_sum'],dt))
        evidence.update(graph_call_count=actor['graph_call_count'],graph_delta_sum=actor['graph_delta_sum'])
        evidence['attempted']=True;self._graph_evaluation_active=True
        try:self.pose_io.one_positive_dt_evaluate(b,dt);evidence['returned']=True
        finally:self._graph_evaluation_active=False
        evidence['after']=self._read_evaluation_state(b,evidence,'after')
        evidence['ag_after']=self.pose_io.read_ag(b);evidence['usd_after']=self.pose_io.read_usd(b,self.timeline)
        evidence['counters_after']=self._actual_counters()
        command_after=getattr(b,'current_command',None)
        evidence['native_command_after']=command_fields(command_after)
        evidence['native_command_identity_unchanged']=command_before is command_after
        if (evidence['counters_before']!=evidence['counters_after']
                or not evidence['native_command_identity_unchanged']
                or evidence['native_command_before']!=evidence['native_command_after']):
            raise RuntimeError('Manual graph evaluation advanced native/physics clocks or changed the native command')
        evidence['invariants']=_compare_evaluation_states(evidence['before'],evidence['after'])
        if abs(actor['graph_delta_sum']-(now-actor['graph_origin_world_time']))>1e-8:
            raise RuntimeError('Explicit graph delta sum differs from actual covered World time')
        actor['graph_epoch_world_time']=now
        evidence['verified']=True;actor['positive_evaluation_evidence']=copy.deepcopy(evidence)
        actor['positive_evaluation_command']=command_before

    def _startup_graph_phase(self,actor,command,now,walk,same_time):
        """Latch release on a real GoTo's first computed previous Walk == 1.

        A same-time cache cannot consume a new phase transition. In particular,
        a curve that becomes ready after a cached hold waits for the next actual
        computation; no graph or World update is added here.
        """
        if same_time:
            if actor['core'].cached_at(now)['operation']=='hold':
                return dict(policy=STARTUP_GRAPH_POLICY,phase='stationary_cache_deferred',cap_active=True)
            if actor['last_startup_phase'] is None:raise RuntimeError('Same-time startup phase cache missing')
            return copy.deepcopy(actor['last_startup_phase'])
        if actor['startup_command'] is not command:
            actor.update(startup_command=command,startup_released=False,startup_release_world_time=None)
        if not actor['startup_released'] and walk==1.:
            actor.update(startup_released=True,startup_release_world_time=now)
        result=dict(policy=STARTUP_GRAPH_POLICY,
            phase='released_for_current_goto' if actor['startup_released'] else 'startup_capped',
            cap_active=not actor['startup_released'],world_time=now,previous_walk=walk,
            command_token=actor['command_token'],native_command_object_id=id(command),
            first_walk_one_world_time=actor['startup_release_world_time'])
        actor['last_startup_phase']=copy.deepcopy(result)
        return result

    def _previous_graph_budget(self,actor,command,now,dt,same_time):
        if same_time:
            if actor['core'].cached_at(now)['operation']=='hold':
                return dict(policy=GRAPH_BUDGET_POLICY,budget_m=0.,reason='same_time_stationary_cache')
            if actor['last_graph_budget'] is None:raise RuntimeError('Same-time graph budget cache missing')
            return copy.deepcopy(actor['last_graph_budget'])
        source=actor['positive_evaluation_evidence']
        result=dict(policy=GRAPH_BUDGET_POLICY,current_world_time=now,current_world_dt=dt,
            current_command_object_id=id(command),source_event_sequence=None,source_world_time=None,
            source_graph_dt=None,source_command_object_id=None,same_command=False,
            source_ag_before=None,source_ag_after=None,source_forward_world_xy=None,
            source_signed_forward_m=None,source_side_m=None,budget_m=0.,reason='first_graph_budget_zero')
        if source is not None:
            epoch=actor['positive_evaluation_time'];source_dt=source['delta_time_seconds']
            if (abs(epoch-(now-dt))>1e-9 or abs(source_dt-dt)>1e-9
                    or source.get('verified') is not True
                    or type(actor['positive_evaluation_event_sequence']) is not int):
                raise RuntimeError('Previous graph budget is not the immediately preceding equal-dt World tick')
            p=source['ag_before'];q=source['ag_after'];heading=_yaw(p['quaternion_xyzw'])-math.pi/2
            forward=[math.cos(heading),math.sin(heading)]
            delta=[q['position_world'][i]-p['position_world'][i] for i in range(2)]
            signed=sum(a*b for a,b in zip(delta,forward));side=-delta[0]*forward[1]+delta[1]*forward[0]
            same=actor['positive_evaluation_command'] is command
            result.update(source_event_sequence=actor['positive_evaluation_event_sequence'],source_world_time=epoch,
                source_graph_dt=source_dt,source_command_object_id=source['native_command_object_id'],same_command=same,
                source_ag_before=copy.deepcopy(p),source_ag_after=copy.deepcopy(q),source_forward_world_xy=forward,
                source_signed_forward_m=signed,source_side_m=side,budget_m=max(0.,signed) if same else 0.,
                reason='previous_same_command_graph_forward' if same else 'changed_command_budget_zero')
        actor['last_graph_budget']=copy.deepcopy(result)
        return result

    def _canonical_ag_setter(self,b,position,quaternion,record):
        evidence=dict(attempted=False,returned=False,verified=False,before=None,after=None,
            ag_before=self.pose_io.read_ag(b),ag_after=None,counters_before=None,counters_after=None,invariants=None)
        record['canonical_ag_setter']=evidence
        evidence['before']=self._read_evaluation_state(b,evidence,'before')
        evidence['positive_output_to_setter_invariants']=_compare_evaluation_states(
            record['positive_dt_evaluation']['after'],evidence['before'])
        if evidence['positive_output_to_setter_invariants']['bones_changed_beyond_numeric_tolerance']:
            raise RuntimeError('Active positive graph output changed before canonical root setter')
        evidence['counters_before']=self._actual_counters()
        evidence['attempted']=True;record['write_attempted']=True
        self.pose_io.write_ag(b,position,quaternion)
        evidence['returned']=True;record['write_returned']=True
        evidence['after']=self._read_evaluation_state(b,evidence,'after')
        evidence['ag_after']=self.pose_io.read_ag(b);evidence['counters_after']=self._actual_counters()
        if evidence['counters_before']!=evidence['counters_after']:
            raise RuntimeError('Canonical AG setter advanced World/timeline/physics/native counters')
        evidence['invariants']=_compare_evaluation_states(evidence['before'],evidence['after'])
        if evidence['invariants']['bones_changed_beyond_numeric_tolerance']:
            raise RuntimeError('Canonical AG setter changed active local bone pose/norms')
        error=_pose_error(evidence['ag_after']['position_world'],evidence['ag_after']['quaternion_xyzw'],position,quaternion)
        evidence['actual_root_error']=error
        if error['position_m']>POSE_EPSILON or error['rotation_rad']>POSE_EPSILON:
            raise RuntimeError('Canonical AG setter failed actual root recovery')
        evidence['verified']=True

    def _publish_usd(self,b,position,quaternion,record):
        evidence=dict(attempted=False,returned=False,verified=False,before=None,after=None,
            counters_before=None,counters_after=None,invariants=None,matrix_publication=None)
        record['usd_root_publication']=evidence
        evidence['before']=self._read_evaluation_state(b,evidence,'before')
        evidence['counters_before']=self._actual_counters()
        evidence['attempted']=True
        try:
            evidence['matrix_publication']=self.pose_io.publish_usd_root(b,position,quaternion,self.timeline)
            evidence['returned']=True
        except Exception as error:
            evidence['matrix_publication']=copy.deepcopy(getattr(error,'evidence',None))
            raise
        if evidence['matrix_publication'].get('status')!='actual_usd_matrix_publication_verified':
            raise RuntimeError('USD matrix publication has no actual passing matrix evidence')
        evidence['after']=self._read_evaluation_state(b,evidence,'after')
        evidence['counters_after']=self._actual_counters()
        if evidence['counters_before']!=evidence['counters_after']:
            raise RuntimeError('World/timeline/physics/native counters advanced during USD publication')
        evidence['invariants']=_compare_evaluation_states(evidence['before'],evidence['after'])
        if evidence['invariants']['bones_changed_beyond_numeric_tolerance']:
            raise RuntimeError('Joint locals changed during USD-only publication')
        evidence['verified']=True

    def _read_evaluation_state(self,b,evidence,key):
        try:return self.pose_io.read_evaluation_state(b)
        except Exception as error:
            evidence[key]=copy.deepcopy(getattr(error,'evidence',None))
            evidence[key+'_readback_error']=type(error).__name__+': '+str(error)
            raise

    def _geometry_check(self,start,end):
        try:
            result=self.geometry.path_is_valid(start,end)
        except Exception:
            raise
        if type(result) is not bool or result is not True:
            raise RuntimeError('Canonical straight chord geometry failed or unknown')
        return copy.deepcopy(self.geometry.last_path_diagnostic)

    def _requested(self,computed):
        position=_vector(computed['position_world'],3,'canonical xyz')
        heading=_number(computed['world_heading_rad'],'canonical world forward heading')
        native_yaw=heading+math.pi/2
        return position,[0.,0.,math.sin(native_yaw/2),math.cos(native_yaw/2)]

    def _compute_before_native(self,actor,b,snap,now,record):
        dt=now-actor['time']
        if dt<0:raise ValueError('Actual world clock moved backwards')
        same_time=actor['last_computed_time']==now
        record.update(requested_actual_dt=dt,same_time_cache=same_time,
                      first_computation=not same_time,core_advanced=False)
        command=getattr(b,'current_command',None)
        kind=command.get_command_name() if command is not None else None
        params=list(getattr(command,'command',[])) if command is not None else []
        record.update(command=kind,command_parameters=params,goto_index=getattr(command,'goto_index',None),
                      native_command_object_id=None if command is None else id(command))
        if kind=='GoTo' and (len(params)!=5 or params[-1]!='_'):
            raise ValueError('Only actual source GoTo with unspecified end rotation is supported')
        if kind not in (None,'GoTo','Idle','LookAround'):
            raise ValueError('Unsupported native root-control command '+str(kind))
        points=snap.get('native_path_points')
        ready=kind=='GoTo' and getattr(command,'is_setup',False) and points is not None
        if ready:
            if not isinstance(getattr(command,'goto_index',None),int) or isinstance(command.goto_index,bool):
                raise ValueError('Actual native GoTo identity missing')
            native_points=[_vector(p,3,'actual native path point') for p in points]
            if len(native_points)<2:raise ValueError('Actual native GoTo curve unavailable')
            sha=hashlib.sha256(json.dumps(native_points,separators=(',',':'),allow_nan=False).encode()).hexdigest()
            if actor['command_object'] is not command:
                actor['command_sequence']+=1
                token=str(b.prim_path)+':GoTo:'+str(command.goto_index)+':'+str(actor['command_sequence'])
                canonical=actor['core'].position_world
                gap=math.dist(canonical,native_points[0])
                record.update(native_curve_points=native_points,native_curve_sha256=sha,native_start_error_m=gap,
                    previous_actual_applied_position=actor['last_applied_position'],
                    previous_actual_to_canonical_numeric_error_m=math.dist(actor['last_applied_position'],canonical))
                surface_bridge=None
                if gap>.05:
                    guard=snap.get('path_guard') or {}
                    projection=guard.get('start_projection')
                    if (guard.get('state')!='planned' or not isinstance(projection,dict)
                            or math.dist(projection['requested_world'],canonical)>1e-6
                            or math.dist(projection['native_surface_world'],native_points[0])>1e-6
                            or math.dist(canonical[:2],native_points[0][:2])>.05
                            or abs(canonical[2]-native_points[0][2])>.15
                            or projection['max_ground_z_delta_m']!=.15):
                        raise ValueError('Actual native path start differs from canonical root without bounded native-surface proof')
                    surface_bridge=copy.deepcopy(projection)
                record['native_surface_start_bridge']=surface_bridge
                bridge=None
                if gap>1e-9:bridge=self._geometry_check(canonical,native_points[0])
                record['native_start_bridge_geometry']=bridge
                self._begin(actor['core'],token,native_points,now,bridge,surface_bridge)
                record['native_curve_binding']=actor['core'].path_binding
                actor.update(command_object=command,command_token=token,path_sha256=sha)
            elif actor['path_sha256']!=sha:
                raise ValueError('Native curve changed under the same GoTo identity')
            walk=_number(snap.get('ag_walk'),'previous actual AG Walk')
            if not 0<=walk<=1:raise ValueError('Previous actual AG Walk outside [0,1]')
            record.update(previous_walk=walk,command_actual_walk_speed=snap.get('actual_walk_speed'),
                          native_curve_sha256=sha,command_token=actor['command_token'])
            budget=self._previous_graph_budget(actor,command,now,dt,same_time)
            record['lagged_graph_budget']=budget
            phase=self._startup_graph_phase(actor,command,now,walk,same_time)
            record['startup_graph_phase']=phase
            computed=actor['core'].advance(actor['command_token'],now,walk,dt,
                graph_forward_budget_m=budget['budget_m'],graph_cap_active=phase['cap_active'])
            if not same_time:actor['advance_computations']+=1
        else:
            record.update(previous_walk=snap.get('ag_walk'),pending_native_curve_or_stationary=True)
            computed=actor['core'].hold(now,dt)
            if not same_time:actor['hold_computations']+=1
        actor['time']=now
        actor['last_computed_time']=now
        record.update(core_advanced=not same_time and computed['arclength_advanced_m']>0,
            actual_core_advance_count=actor['advance_computations'],actual_core_hold_count=actor['hold_computations'])
        record['core_computation']=copy.deepcopy(computed)
        return computed

    def _begin(self,core,token,points,now,bridge,surface_bridge=None):
        if bridge is None:core.begin(token,points,now)
        else:core.begin(token,points,now,bridge_validated=True,
                        bridge_start_world=bridge['start_position_world'],
                        bridge_end_world=bridge['end_position_world'],
                        native_surface_bridge=surface_bridge)

    def apply(self,b,phase):
        record=dict(mode=MODE,phase=phase,status='failed',world_time=self._time(),
                    skel_path=str(b.prim_path),native_root_delta_discarded=True,
                    requested_pose=None,ag_before=None,ag_after=None,usd_after=None,
                    write_attempted=False,write_returned=False,geometry=None,error=None)
        try:
            if self.failure is not None:raise RuntimeError('Previous kinematic root-control failure is sticky')
            if self._graph_evaluation_active:raise RuntimeError('Unexpected native callback during graph evaluation')
            self.register(b)
            frozen=self.settings.get('/sage_benchmark/annotation_frozen')
            barrier=self.settings.get('/exts/people_sim/character_barrier_open')
            if type(frozen) is not bool or type(barrier) is not bool:
                raise ValueError('Frozen/barrier settings are unknown')
            if frozen or not barrier:
                record.update(status='skipped_frozen_or_barrier_closed',core_advanced=False)
                self.emit('kinematic_root_control',**record);return record
            actor=self.actors[record['skel_path']];now=record['world_time']
            snap=self.snapshot(b);record['raw_native_snapshot']=copy.deepcopy(snap)
            record['ag_before']=self.pose_io.read_ag(b)
            if phase=='before_native':computed=self._compute_before_native(actor,b,snap,now,record)
            elif phase=='post_app':
                record.update(requested_actual_dt=now-actor['time'],same_time_cache=actor['last_computed_time']==now,
                    first_computation=False,actual_core_advance_count=actor['advance_computations'],
                    actual_core_hold_count=actor['hold_computations'])
                computed=actor['core'].cached_at(now)
                record.update(core_computation=copy.deepcopy(computed),cache_only=True,core_advanced=False)
            else:raise ValueError('Unknown kinematic root-control phase')
            position,quaternion=self._requested(computed)
            record['requested_pose']=dict(position_world=position,quaternion_xyzw=quaternion)
            record['discarded_raw_ag_position_delta_m']=math.dist(_vector(record['ag_before']['position_world'],3,'raw AG xyz'),position)
            record['geometry']=self._geometry_check(actor['last_applied_position'],position)
            if phase=='post_app':
                self._one_positive_graph_evaluation(actor,b,now,record)
                record['discarded_positive_graph_root_pose']=copy.deepcopy(record['positive_dt_evaluation']['ag_after'])
                self._canonical_ag_setter(b,position,quaternion,record)
                self._publish_usd(b,position,quaternion,record)
            else:
                record['write_attempted']=True
                self.pose_io.write_ag(b,position,quaternion);record['write_returned']=True
            actual=self.pose_io.read_ag(b);record['ag_after']=actual
            error=_pose_error(actual['position_world'],actual['quaternion_xyzw'],position,quaternion)
            record['ag_pose_error']=error
            if error['position_m']>POSE_EPSILON or error['rotation_rad']>POSE_EPSILON:
                raise RuntimeError('Immediate actual AG root readback did not match requested pose')
            usd=self.pose_io.read_usd(b,self.timeline);record['usd_after']=usd
            usd_error=_pose_error(usd['position_world'],usd['quaternion_xyzw'],position,quaternion)
            record['usd_pose_error']=usd_error
            usd_matches=usd_error['position_m']<=POSE_EPSILON and usd_error['rotation_rad']<=POSE_EPSILON
            record['usd_matches_canonical']=usd_matches
            if phase=='post_app' and not usd_matches:
                raise RuntimeError('USD root not synchronized with actual controlled AG pose; unsupported without extra update')
            actor.update(last_applied_position=_vector(actual['position_world'],3,'actual applied root'),
                         last_applied_quaternion=_vector(actual['quaternion_xyzw'],4,'actual applied quaternion'),
                         last_canonical_position=position)
            record.update(status='actual_ag_and_usd_readback_verified' if phase=='post_app' else 'actual_ag_verified_usd_publication_pending',core_reseeded_from_ag=False,
                          visual_pixels_verified=False)
            sequence=self.emit('kinematic_root_control',**record)
            if phase=='post_app':actor['positive_evaluation_event_sequence']=sequence
            return record
        except Exception as error:
            record.update(error=type(error).__name__+': '+str(error),geometry_last_diagnostic=copy.deepcopy(self.geometry.last_path_diagnostic))
            if self.failure is None:self.failure=copy.deepcopy(record)
            self.emit('kinematic_root_control',**record)
            raise

    def after_app_update(self):
        if set(self.behaviors)!=set(self.actors):
            raise RuntimeError('Missing expected kinematic root-controlled actors')
        return {key:self.apply(self.behaviors[key],'post_app') for key in sorted(self.actors)}


def register(behavior):
    key=str(behavior.prim_path)
    if key in _REGISTERED and _REGISTERED[key] is not behavior:
        raise ValueError('Behavior replaced under the same root-control identity')
    _REGISTERED[key]=behavior
    if _RUNTIME is not None:_RUNTIME.register(behavior)


def configure(world,timeline,settings,initial,geometry,snapshot,emit,*,counts_getter):
    global _RUNTIME
    if _RUNTIME is not None:raise RuntimeError('Kinematic root runtime cannot be reconfigured')
    _RUNTIME=KinematicRootRuntime(world,timeline,settings,initial,geometry,snapshot,emit,counts_getter=counts_getter)
    for behavior in _REGISTERED.values():_RUNTIME.register(behavior)
    if set(_RUNTIME.behaviors)!=set(_RUNTIME.actors):raise RuntimeError('Initial expected actor registrations incomplete')
    return _RUNTIME


def before_native(behavior):
    if _RUNTIME is None:raise RuntimeError('Kinematic runtime missing before armed native callback')
    return _RUNTIME.apply(behavior,'before_native')


def after_app_update():
    if _RUNTIME is None:raise RuntimeError('Kinematic runtime missing after armed app update')
    return _RUNTIME.after_app_update()
