"""Keep the original FLUX oracle, freezing only private annotation passes."""
import importlib.util
import json
import control_phase_journal as phase_journal
import math
import numpy as np
import carb.settings
from isaacsim.core.api import World
import omni.usd
from pxr import Sdf, Gf, Usd, UsdGeom
from oracle_retreat_fix import OracleRetreatGuardMixin
from oracle_visual_gate import OracleVisualGate, VISUAL_ORACLE_CONTROL

spec = importlib.util.spec_from_file_location('sage_original_follower', '/workspace/FLUX/datagen/follow_script/cylinder_follow_tracking.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class BenchmarkFollowerBehavior(OracleRetreatGuardMixin, module.FollowerBehavior):
    def on_init(self):
        super().on_init()
        import tracking_episode_collection_camera_only as adapter
        adapter.collector._benchmark_oracle_runtime = self

    def _get_prim_pose(self, prim):
        if getattr(self, '_benchmark_visual_gate_active', False) and prim == getattr(self, 'target_prim', None):
            if not getattr(self, '_benchmark_navigation_allowed', False):
                raise RuntimeError('Visual-loss control must not query hidden target pose')
            self._benchmark_target_pose_queries = getattr(self, '_benchmark_target_pose_queries', 0) + 1
        return super()._get_prim_pose(prim)

    def _visible_target_yaw_error(self, vis_angle, robot_forward_2d, dir_human):
        decision = getattr(self, '_benchmark_visual_decision', {})
        if getattr(self, '_benchmark_visual_gate_active', False) and decision.get('image_yaw_error_rad') is not None:
            return decision['image_yaw_error_rad']
        return super()._visible_target_yaw_error(vis_angle, robot_forward_2d, dir_human)

    def _evaluate_route_body_command(self, body_cmd, delta_time, yaw, *, current=None, target=None, too_close=None):
        """Visible-target route input before native smoothing and NPC avoidance."""
        from oracle_route_follow import route_follow_command, OracleRouteError
        from oracle_navmesh_geometry import StrictOracleNavmeshGeometry
        if not self._benchmark_navigation_allowed:
            raise RuntimeError('Route planner must not run during visual loss')
        if current is None:
            current, _ = self._get_prim_pose(self.follower_prim)
        # Native control has just appended this visible observation. No future
        # or hidden person pose is queried by this route correction.
        target = np.asarray(self.target_pos_history[-1] if target is None else target, dtype=float)
        geometry = StrictOracleNavmeshGeometry(self.navmesh,
            point_factory=lambda point: module.carb.Float3(*map(float,point)),
            agent_radius=float(self.my_radius), max_navmesh_snap=float(self.max_navmesh_snap))
        queries=[]
        def plan_path(start,end):
            record=dict(start=list(map(float,start)),end=list(map(float,end)),
                        agent_radius_m=float(self.my_radius),agent_height_m=.5,
                        status='projecting_endpoints',points=None,endpoint_projections=[],
                        shortest_path_called=False,projected_start=None,projected_end=None)
            queries.append(record)
            projected=[]
            for point in (start,end):
                value=geometry._project(point)
                snap=None if value is None else float(np.linalg.norm(value[:2]-point[:2]))
                record['endpoint_projections'].append(dict(requested=list(map(float,point)),
                    closest=None if value is None else value.tolist(),xy_snap_m=snap,
                    limit_m=geometry.endpoint_snap,native_query_calls=1))
                projected.append(value)
            if any(value is None for value in projected):
                record['status']='endpoint_unavailable'
                return None
            if any(item['xy_snap_m']>geometry.endpoint_snap for item in record['endpoint_projections']):
                record['status']='endpoint_snap_rejected'
                return None
            record.update(status='querying',shortest_path_called=True,
                projected_start=projected[0].tolist(),projected_end=projected[1].tolist())
            result=self.navmesh.query_shortest_path(
                module.carb.Float3(*map(float,projected[0])),module.carb.Float3(*map(float,projected[1])),
                agent_radius=float(self.my_radius),agent_height=.5)
            if result is None:
                record['status']='no_path'
                return None
            points=[[float(point[i]) for i in range(3)] for point in result.get_points()]
            record.update(status='returned',points=points)
            return points
        geometry_records=[]
        def path_is_valid(start,end):
            try:
                return geometry.path_is_valid(start,end)
            finally:
                geometry_records.append(geometry.last_path_diagnostic)
        forward,left=self._forward_left_vectors(yaw)
        def bind(record):
            generation=getattr(self,'_benchmark_route_generation',0)+1
            self._benchmark_route_generation=generation
            record.update(native_route_queries=queries,strict_geometry_records=geometry_records,
                navmesh_geometry=geometry.configuration(),control_dt=float(delta_time),
                route_token=dict(generation=generation,
                    control_world_time=float(World.instance().current_time),
                    observation_frame=self._benchmark_visual_decision['observation_frame']),
                target_pose_source='fresh_observation_gated_privileged_pose_history',
                stage='before_native_smoothing_orca_and_projection')
            self._benchmark_route_diagnostic=record
        try:
            corrected,record=route_follow_command(body_cmd,current_position=current,
                target_position=target,forward=forward,left=left,
                forward_limit=float(self.forward_velocity),lateral_limit=float(self.lateral_velocity),
                allow_navigation=True,too_close=(self._last_state=='TOO_CLOSE' if too_close is None else too_close),
                motion_type=self.motion_type,path_is_valid=path_is_valid,plan_path=plan_path)
        except OracleRouteError as error:
            bind(error.route_diagnostic)
            raise
        bind(record)
        return np.asarray(corrected,dtype=np.float32)

    def _benchmark_begin_visible_detour(self,current,target,yaw,dt):
        from oracle_visible_detour import classify_probe,VISIBLE_DETOUR_CONTROL
        import copy
        if not self._benchmark_navigation_allowed:
            raise RuntimeError('Visible detour precheck reached hidden target control')
        record=dict(configuration=copy.deepcopy(VISIBLE_DETOUR_CONTROL),
            native_identity=copy.deepcopy(self._benchmark_visible_detour_identity),
            mode='preparing',completed=False,control_world_time=float(World.instance().current_time),
            control_dt=float(dt),observation_frame=self._benchmark_visual_decision['observation_frame'],
            current_position_world=np.asarray(current,dtype=float).tolist(),
            observed_target_position_world=np.asarray(target,dtype=float).tolist(),
            euclidean_distance_m=float(np.linalg.norm(np.asarray(target)[:2]-np.asarray(current)[:2])),
            prior_native_state=self._last_state,probe=None,geometry_error=None,
            body_geometry_reused=False,native_state_selection=None)
        self._benchmark_visible_detour_record=record
        self._benchmark_visual_decision['visible_detour']=record
        try:
            self._evaluate_route_body_command(np.zeros(3),dt,yaw,current=current,target=target,too_close=False)
            record['probe']=copy.deepcopy(self._benchmark_route_diagnostic)
            record['mode']=classify_probe(record['probe'])
            distance=record['euclidean_distance_m'];closing=bool(self._target_is_closing_on_follower(np.asarray(current)))
            native_retreat=bool(self._should_enter_too_close(distance,distance<=self._goal_stop_radius(),closing))
            native_hysteresis=bool(self._last_state=='TOO_CLOSE' and distance<self._too_close_distance()+max(.04,self.my_radius*.15))
            record['native_closing_inputs']=dict(target_history_world=[np.asarray(p,dtype=float).tolist() for p in self.target_pos_history[-2:]],
                stuck_move_epsilon_m=float(self.stuck_move_eps))
            record['native_euclidean_retreat']=dict(target_closing=closing,too_close_distance_m=float(self._too_close_distance()),
                safe_min_m=float(self.safe_dis_min),hysteresis_exit_m=float(self._too_close_distance()+max(.04,self.my_radius*.15)),
                predicate=native_retreat,hysteresis=native_hysteresis,would_retreat=bool(native_retreat or native_hysteresis))
            if record['mode'] in ('known_unavailable_hold','verified_route_standoff_hold'):
                self._benchmark_visible_route_hold(current,dt,record)
                return False
            return True
        except Exception as error:
            record['geometry_error']=type(error).__name__+': '+str(error)
            if record['probe'] is None:record['probe']=copy.deepcopy(self._benchmark_route_diagnostic)
            raise

    def _benchmark_detour_native_command(self):
        record=self._benchmark_visible_detour_record;probe=record['probe']
        if record['mode']!='verified_detour':raise RuntimeError('Detour command lacks this-tick legal path')
        distance=float(probe['path_length_m']);waypoint=probe['selected_waypoint_world']
        waypoint=None if waypoint is None else np.asarray(waypoint,dtype=np.float32)
        self.cached_path=[np.asarray(p,dtype=np.float32) for p in probe['route_points_world']]
        current=np.asarray(record['current_position_world'],dtype=np.float32)
        self.cached_waypoint_idx=self._initial_waypoint_idx_for_path(current,self.cached_path)
        self.last_target_pos=np.asarray(record['observed_target_position_world'],dtype=np.float32)
        self._current_nav_waypoint=None if waypoint is None else waypoint.copy()
        self._last_nav_path_distance=self._last_tracking_distance=distance
        self._last_path_detour_active=True;self._nav_dominant=True
        state='AT_GOAL' if probe['state']=='route_standoff_reached_stopped' else 'NAV_OMNI'
        self._last_state=state
        record['native_state_selection']=dict(state=state,tracking_distance_m=distance,
            too_close_active=False,force_nav_for_detour=True,
            selected_waypoint_world=None if waypoint is None else waypoint.tolist())
        return np.asarray(probe['output_body_command'],dtype=np.float32),waypoint,distance

    def _route_follow_body_command(self,body_cmd,delta_time,yaw):
        from oracle_visible_detour import replay_probe_command
        record=getattr(self,'_benchmark_visible_detour_record',None)
        if record is not None and record['mode']=='verified_detour':
            current,_=self._get_prim_pose(self.follower_prim)
            target=np.asarray(self.target_pos_history[-1],dtype=float)
            command,route=replay_probe_command(record['probe'],body_cmd,current,target)
            if self._last_state=='TOO_CLOSE':raise RuntimeError('Blocked visible detour entered Euclidean retreat')
            self._benchmark_route_diagnostic=route;record['body_geometry_reused']=True
            return command
        return self._evaluate_route_body_command(body_cmd,delta_time,yaw)

    def _benchmark_visible_route_hold(self,current,dt,record):
        from oracle_navmesh_geometry import StrictOracleNavmeshGeometry
        from oracle_stationary_hold import stationary_hold_snapshot
        from oracle_occlusion import OracleOcclusionSelector
        current=np.asarray(current,dtype=float)
        geometry=StrictOracleNavmeshGeometry(self.navmesh,
            point_factory=lambda p:module.carb.Float3(*map(float,p)),
            agent_radius=float(self.my_radius),max_navmesh_snap=float(self.max_navmesh_snap))
        valid=geometry.path_is_valid(current,current)
        record['strict_stationary_path']=geometry.last_path_diagnostic
        if valid is not True:raise RuntimeError('Visible route hold is outside strict NavMesh')
        config=OracleOcclusionSelector().configuration()
        if (not self.dynamic_avoidance_enabled or float(self.orca_time_horizon)!=config['stationary_hold_prediction_horizon_seconds']
                or float(self.orca_clearance_margin)!=config['stationary_hold_clearance_margin_m']):
            raise RuntimeError('Visible hold changed native NPC policy')
        obstacles=[];native_obstacles=[]
        for path,position,radius,velocity in module.FollowerBehavior._iter_dynamic_obstacles(self):
            native_obstacles.append(dict(path=path,position_xy=np.asarray(position,dtype=float).tolist(),raw_radius_m=float(radius),
                estimated_velocity_xy_mps=np.asarray(velocity,dtype=float).tolist()))
            obstacles.append(dict(path=path,pos=np.asarray(position,dtype=float),vel=np.asarray(velocity,dtype=float),
                radius=self._orca_combined_radius(radius)))
        snapshot=stationary_hold_snapshot(carb.settings.get_settings().get('/sage_benchmark/oracle_expected_npc_skel_paths'),
            obstacles,current[:2],world_time=record['control_world_time'],horizon=float(self.orca_time_horizon),
            clearance_margin=float(self.orca_clearance_margin))
        margin,_,closing=module.FollowerBehavior._orca_velocity_margin(self,current[:2],np.zeros(2),obstacles)
        if not math.isfinite(float(margin)) or not isinstance(closing,(bool,np.bool_)):
            raise RuntimeError('Visible hold NPC prediction is unknown')
        record['native_obstacles']=native_obstacles
        record['native_robot_radii']=dict(my_radius_m=float(self.my_radius),dynamic_avoidance_radius_m=float(self.dynamic_avoidance_radius))
        record['stationary_npc']=dict(snapshot=snapshot,obstacle_count=len(obstacles),
            minimum_predicted_margin_m=float(margin),closing=bool(closing),
            predicted_safe=bool(margin>=0. and not closing),prediction_is_not_termination=True)
        error=self._benchmark_visual_decision.get('image_yaw_error_rad')
        if error is None or not math.isfinite(float(error)):
            raise RuntimeError('Visible route hold lacks current image yaw')
        angular=float(np.clip(VISUAL_ORACLE_CONTROL['image_yaw_gain']*float(error),-self.turn_velocity,self.turn_velocity))
        record['visible_yaw']=dict(source='current_visible_mask_center',image_yaw_error_rad=float(error),
            gain=VISUAL_ORACLE_CONTROL['image_yaw_gain'],turn_limit_rps=float(self.turn_velocity),command_rps=angular)
        human_in_frame=self.human_in_frame
        self._search_without_translation(dict(self._benchmark_visual_decision,search_yaw_rps=angular),dt,advance_debug=False)
        self.human_in_frame=human_in_frame
        self._last_state='VISIBLE_ROUTE_HOLD';self._publish_diagnostics()
        actual,_=self._get_prim_pose(self.follower_prim)
        if np.linalg.norm(np.asarray(actual,dtype=float)-current)>2e-6:
            raise RuntimeError('Known unavailable route hold moved the carrier')
        record.update(completed=True,published_position_world=np.asarray(actual,dtype=float).tolist(),
            published_command=[float(self._last_cmd_linear),float(self._last_cmd_lateral),float(self._last_cmd_angular)],
            publication_completed=True)

    def _apply_body_command(self, body_cmd, face_target_2d, delta_time, yaw):
        if getattr(self, '_benchmark_visual_gate_active', False):
            decision = self._benchmark_visual_decision
            if not decision['allow_navigation']:
                raise RuntimeError('Native navigation called during visual loss')
            if carb.settings.get_settings().get('/sage_benchmark/oracle_occlusion_aware'):
                body_cmd = self._route_follow_body_command(body_cmd, delta_time, yaw)
            # Keep the RGB camera facing the observed person while native NavMesh
            # handles translation. Avoid replacing image yaw with a GT bearing.
            body_cmd = np.asarray(body_cmd, dtype=np.float32).copy()
            error = decision['image_yaw_error_rad']
            body_cmd[2] = float(np.clip(VISUAL_ORACLE_CONTROL['image_yaw_gain'] * error, -self.turn_velocity, self.turn_velocity))
            if self._last_state != 'TOO_CLOSE' and abs(error) > math.radians(15):
                body_cmd[:2] *= max(0.0, 1.0 - (abs(error)-math.radians(15))/math.radians(15))
        return super()._apply_body_command(body_cmd, face_target_2d, delta_time, yaw)

    def _search_without_translation(self, decision, elapsed, *, advance_debug=True):
        self.prev_body_action[:] = 0.0
        self.prev_linear_vel = 0.0
        self.prev_angular_vel = float(decision['search_yaw_rps'])
        self._last_cmd_linear = self._last_cmd_lateral = 0.0
        self._last_cmd_angular = self.prev_angular_vel
        self._last_state = 'VISUAL_SEARCH'
        self.human_in_frame = False
        if advance_debug:self._debug_time += elapsed
        self._nav_dominant = False
        # Rotate the hidden carrier in place. No target pose, ORCA adjustment,
        # NavMesh snapping, cached waypoint or residual velocity is consumed.
        angle_degrees = math.degrees(self.prev_angular_vel * elapsed)
        for op in UsdGeom.Xformable(self.follower_prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
                value = op.Get()
                op.Set(Gf.Vec3d(value[0], value[1], value[2] + angle_degrees))
            elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                op.Set(Gf.Rotation(Gf.Vec3d(0, 0, 1), angle_degrees).GetQuat() * op.Get())
        self._publish_diagnostics()

    def _iter_dynamic_obstacles(self):
        context=getattr(self,'_benchmark_memory_native_context',None)
        if context is not None:
            return iter(context['obstacles'])
        return super()._iter_dynamic_obstacles()

    def _capture_visible_memory(self,decision,now):
        from oracle_memory_recovery import FrozenRouteRecovery
        if not hasattr(self,'_benchmark_memory'):self._benchmark_memory=FrozenRouteRecovery()
        occlusion=self._benchmark_occlusion_diagnostic
        route_hold=(getattr(self,'_benchmark_visible_detour_record',None) or {}).get('mode') in ('known_unavailable_hold','verified_route_standoff_hold')
        if not route_hold and (not isinstance(occlusion,dict) or occlusion.get('geometry_error')
                or not occlusion.get('motion_projection',{}).get('applied_after_native_motion_projection')):
            raise RuntimeError('Visible motion did not complete; cannot seed recovery memory')
        actual,_=self._get_prim_pose(self.follower_prim)
        decision['memory_capture']=self._benchmark_memory.capture(self._benchmark_route_diagnostic,
            frame=decision['observation_frame'],observation_time=decision['observation_world_time'],
            now=now,applied_position=actual)

    def _advance_memory_recovery(self,decision,now,elapsed):
        from oracle_memory_recovery import FrozenRouteRecovery, MEMORY_CONTROL
        from oracle_memory_runtime import execute_memory_tick
        from oracle_navmesh_geometry import StrictOracleNavmeshGeometry
        from oracle_small_step_projection import project_with_zero_step_only
        if not hasattr(self,'_benchmark_memory'):self._benchmark_memory=FrozenRouteRecovery()
        geometry=StrictOracleNavmeshGeometry(self.navmesh,
            point_factory=lambda p:module.carb.Float3(*map(float,p)),
            agent_radius=float(self.my_radius),max_navmesh_snap=float(self.max_navmesh_snap))
        applied,record=execute_memory_tick(self,decision,now=now,dt=elapsed,
            native=module.FollowerBehavior,geometry=geometry,
            expected_npc_paths=carb.settings.get_settings().get('/sage_benchmark/oracle_expected_npc_skel_paths'),
            project=project_with_zero_step_only)
        if record['state']!='memory_motion_applied':
            self._search_without_translation(decision,elapsed)
        else:
            current=np.asarray(record['current_position_world'],dtype=float)
            velocity=(applied[:2]-current[:2])/elapsed
            body=self._world_to_body_velocity(velocity,record['yaw_rad'])
            self.prev_body_action=np.array([*body,record['applied_yaw_rps']],dtype=np.float32)
            self.prev_linear_vel=self._last_cmd_linear=float(body[0])
            self._last_cmd_lateral=float(body[1])
            self.prev_angular_vel=self._last_cmd_angular=float(record['applied_yaw_rps'])
            self._last_state='MEMORY_ROUTE';self.human_in_frame=False
            self._debug_time+=elapsed;self._nav_dominant=False
            parent=self.follower_prim.GetParent()
            local=Gf.Vec3d(*map(float,applied))
            if parent and parent.IsValid():
                local=UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse().Transform(local)
            ops=UsdGeom.Xformable(self.follower_prim).GetOrderedXformOps()
            if sum(op.GetOpType()==UsdGeom.XformOp.TypeTranslate for op in ops)!=1:
                raise RuntimeError('Memory motion requires one carrier translation op')
            angle=math.degrees(self.prev_angular_vel*elapsed)
            for op in ops:
                kind=op.GetOpType()
                if kind==UsdGeom.XformOp.TypeTranslate:op.Set(local)
                elif kind==UsdGeom.XformOp.TypeRotateXYZ:
                    value=op.Get();op.Set(Gf.Vec3d(value[0],value[1],value[2]+angle))
                elif kind==UsdGeom.XformOp.TypeOrient:
                    op.Set(Gf.Rotation(Gf.Vec3d(0,0,1),angle).GetQuat()*op.Get())
            self._publish_diagnostics()
        actual,_=self._get_prim_pose(self.follower_prim)
        actual=np.asarray(actual,dtype=float)
        if actual.shape!=(3,) or not np.isfinite(actual).all() or np.linalg.norm(actual-applied)>MEMORY_CONTROL['numerical_position_epsilon_m']:
            raise RuntimeError('Published memory carrier differs from verified projected pose')
        record['published_position_world']=actual.tolist()
        record['publication_completed']=True

    def _orca_progress_direction(self,current_xy,preferred):
        context=getattr(self,'_benchmark_memory_native_context',None)
        if context is not None:
            native=module.FollowerBehavior._orca_progress_direction(self,current_xy,preferred)
            context['record']['progress_calls'].append(dict(current_position_xy=np.asarray(current_xy,dtype=float).tolist(),
                preferred_velocity=np.asarray(preferred,dtype=float).tolist(),
                bound_waypoint_world=context['selected_waypoint_world'],source_generation=context['source_generation'],
                selected_direction=None if native is None else np.asarray(native,dtype=float).tolist()))
            return native
        # The original native ORCA scores route progress using its older cached
        # waypoint, even when the current visible detour corrected body_cmd.
        # Retain that original result as evidence; change only this preference.
        native_waypoint=getattr(self,'_current_nav_waypoint',None)
        old_waypoint=None if native_waypoint is None else np.asarray(native_waypoint,dtype=float).tolist()
        old_waypoint_dtype=None if native_waypoint is None else np.asarray(native_waypoint).dtype.str
        old_path=[np.asarray(point,dtype=float).tolist() for point in getattr(self,'cached_path',[])]
        old_index=int(getattr(self,'cached_waypoint_idx',0))
        native=module.FollowerBehavior._orca_progress_direction(self,current_xy,preferred)
        if not carb.settings.get_settings().get('/sage_benchmark/oracle_occlusion_aware'):
            return native
        from oracle_route_progress import select_route_progress
        decision=getattr(self,'_benchmark_visual_decision',{})
        selected,record=select_route_progress(native,current_xy=current_xy,
            preferred_world_velocity=preferred,
            allow_navigation=bool(getattr(self,'_benchmark_navigation_allowed',False)),
            too_close=self._last_state=='TOO_CLOSE',motion_type=self.motion_type,
            route_diagnostic=getattr(self,'_benchmark_route_diagnostic',None),
            control_world_time=float(World.instance().current_time),
            observation_frame=decision.get('observation_frame'))
        calls=getattr(self,'_benchmark_route_progress_calls',None)
        if not isinstance(calls,list):
            raise RuntimeError('Native ORCA progress called outside a benchmark control tick')
        record.update(native_current_waypoint_world=old_waypoint,
            native_current_waypoint_dtype=old_waypoint_dtype,
            native_cached_path_world=old_path,native_cached_waypoint_index=old_index,
            call_index=len(calls))
        calls.append(record)
        return selected

    def _orca_adjust_world_velocity(self, current_pos, preferred_world_vel, yaw, allow_lateral=True):
        if carb.settings.get_settings().get('/sage_benchmark/oracle_retreat_fix'):
            adjusted = super()._orca_adjust_world_velocity(current_pos, preferred_world_vel, yaw, allow_lateral=allow_lateral)
        else:
            adjusted = module.FollowerBehavior._orca_adjust_world_velocity(self, current_pos, preferred_world_vel, yaw, allow_lateral=allow_lateral)
        if carb.settings.get_settings().get('/sage_benchmark/oracle_occlusion_aware'):
            if not getattr(self, '_benchmark_navigation_allowed', False):
                raise RuntimeError('Occlusion navigation must not run during visual loss')
            adjusted = self._visible_occlusion_velocity(current_pos, adjusted, yaw, allow_lateral)
        return adjusted

    def _project_motion_to_navmesh(self, current_pos, desired_pos, desired_dir, mode):
        # Native snapping and edge probes can change the direction of a valid
        # retreat command. Check that final displacement using only this tick's
        # already observed target; do not query its pose again after projection.
        enabled = bool(carb.settings.get_settings().get('/sage_benchmark/oracle_occlusion_aware'))
        diagnostic = getattr(self, '_benchmark_occlusion_diagnostic', None)
        try:
            if enabled:
                from oracle_small_step_projection import project_with_zero_step_only
                result,native_rejected,small_step_diagnostic=project_with_zero_step_only(
                    module.FollowerBehavior._project_motion_to_navmesh,self,
                    current_pos,desired_pos,desired_dir,mode)
            else:
                return super()._project_motion_to_navmesh(current_pos,desired_pos,desired_dir,mode)
            if not isinstance(diagnostic, dict):
                raise RuntimeError('Native projection has no current occlusion decision')
            values = [np.asarray(point, dtype=float) for point in
                      (current_pos, desired_pos, result,
                       diagnostic['observed_target_position_world'])]
            if any(point.shape != (3,) or not np.isfinite(point).all() for point in values):
                raise RuntimeError('Native projection returned invalid world coordinates')
            current, requested, native_position, target = values
            if not isinstance(native_rejected, (bool, np.bool_)):
                raise RuntimeError('Native projection returned an unknown rejection state')
            native_rejected = bool(native_rejected)
            retreat_rejected = False
            native_approach = final_approach = None
            if diagnostic['too_close']:
                delta = target[:2] - current[:2]
                length = float(np.linalg.norm(delta))
                if length <= 1e-8:
                    retreat_rejected = float(np.linalg.norm(native_position[:2]-current[:2])) > 1e-8
                    native_approach = 0.
                else:
                    direction = delta / length
                    native_approach = float(np.dot(native_position[:2]-current[:2], direction))
                    retreat_rejected = native_approach > 1e-6
            from oracle_navmesh_geometry import StrictOracleNavmeshGeometry
            from oracle_motion_guard import guard_native_projection
            geometry=StrictOracleNavmeshGeometry(self.navmesh,
                point_factory=lambda point:module.carb.Float3(*map(float,point)),
                agent_radius=float(self.my_radius),max_navmesh_snap=float(self.max_navmesh_snap))
            applied,rejected,geometry_diagnostic=guard_native_projection(
                geometry,current,native_position,native_rejected,retreat_rejected,
                intentional_hold=diagnostic.get('selected_id') in ('safe_hold','blocked_hold'))
            if diagnostic['too_close']:
                final_approach = 0. if rejected else native_approach
            diagnostic['motion_projection'] = dict(
                applied_after_native_motion_projection=True, mode=str(mode),
                requested_position_world=requested.tolist(),
                native_position_world=native_position.tolist(),
                applied_position_world=applied.tolist(),
                native_rejected=native_rejected, retreat_rejected=retreat_rejected,
                final_rejected=rejected, native_target_approach_m=native_approach,
                applied_target_approach_m=final_approach)
            diagnostic['motion_projection'].update(geometry_diagnostic)
            diagnostic['motion_projection']['native_small_step_policy']=small_step_diagnostic
            return np.asarray(applied, dtype=np.asarray(current_pos).dtype), rejected
        except Exception as error:
            if not enabled:
                raise
            if not isinstance(diagnostic, dict):
                diagnostic = dict(state='runtime_projection_error', private_oracle_only=True)
                self._benchmark_occlusion_diagnostic = diagnostic
            if hasattr(error,'guard_diagnostic'):
                diagnostic['motion_projection']=dict(error.guard_diagnostic,guard_failed_before_apply=True)
            diagnostic['geometry_error'] = type(error).__name__+': '+str(error)
            raise

    def _visible_occlusion_velocity(self, current_pos, preferred, yaw, allow_lateral):
        from oracle_occlusion import OracleOcclusionSelector, estimate_observed_target_velocity
        from oracle_navmesh_geometry import StrictOracleNavmeshGeometry
        import tracking_episode_collection_camera_only as adapter
        import omni.timeline
        from omni.physx import get_physx_scene_query_interface
        now = float(World.instance().current_time)
        if not hasattr(self, '_benchmark_occlusion_selector'):
            self._benchmark_occlusion_selector = OracleOcclusionSelector()
        try:
            if abs(float(self._benchmark_control_dt)-self._benchmark_occlusion_selector.horizons[0])>1e-6:
                raise RuntimeError('Oracle first visibility horizon differs from the actual physical control step')
            # Native on_update has just appended a visibility-gated target pose.
            # Reset this history on reacquisition; never continue hidden GT.
            target = np.asarray(self.target_pos_history[-1], dtype=float)
            history = getattr(self, '_benchmark_observed_pose_history', [])
            previous_time = getattr(self, '_benchmark_observed_pose_time', None)
            if previous_time is None or now > previous_time:
                history.append(target.copy())
                history = history[-5:]
            dt = now-previous_time if previous_time is not None and now>previous_time else float(self._benchmark_control_dt)
            self._benchmark_observed_pose_history = history
            self._benchmark_observed_pose_time = now
            target_velocity, history_diagnostic = estimate_observed_target_velocity(history, dt)
            stage = omni.usd.get_context().get_stage()
            camera = stage.GetPrimAtPath(adapter.collector._benchmark_policy_camera_prim_path)
            if not camera.IsValid():
                raise RuntimeError('Actual RGB camera prim is unavailable')
            timecode = omni.timeline.get_timeline_interface().get_current_time()*stage.GetTimeCodesPerSecond()
            xyz = UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode(timecode)).ExtractTranslation()
            camera_eye = np.array([float(xyz[i]) for i in range(3)])
            scene_query = get_physx_scene_query_interface()

            def ray_blocked(eye, point):
                delta = np.asarray(point)-eye
                distance = float(np.linalg.norm(delta))
                if distance<=.04:
                    return False
                direction = delta/distance
                hit = scene_query.raycast_closest(module.carb.Float3(*map(float, eye)),
                    module.carb.Float3(*map(float, direction)), distance-.04)
                if not isinstance(hit, dict) or not isinstance(hit.get('hit'), (bool, np.bool_)):
                    raise RuntimeError('Scene ray returned no hit status')
                # Collision on the carrier is disabled in this inspection.
                # A remaining self hit is unknown; do not call it a clear ray.
                hit_paths = [str(hit.get(key) or '') for key in ('rigidBody', 'collision')]
                own_path = str(self.follower_prim.GetPath())
                target_path = str(self.target_prim.GetPath())
                for hit_path in hit_paths:
                    if not hit['hit'] or not hit_path:
                        continue
                    if (hit_path==own_path or hit_path.startswith(own_path+'/')
                            or hit_path=='/World/Robot' or hit_path.startswith('/World/Robot/')):
                        raise RuntimeError('Main-camera visibility ray hit robot self geometry')
                    if (hit_path==target_path or hit_path.startswith(target_path+'/')
                            or target_path.startswith(hit_path+'/')):
                        raise RuntimeError('Main-camera visibility ray hit target self geometry; static LOS is unknown')
                return bool(hit['hit'])

            # Native convenience projection swallows API errors into None. A
            # forecast failure must distinguish unknown geometry from an
            # explicitly missing point, including every intermediate sample.
            navmesh_geometry = StrictOracleNavmeshGeometry(self.navmesh,
                point_factory=lambda point:module.carb.Float3(*map(float,point)),
                agent_radius=float(self.my_radius),max_navmesh_snap=float(self.max_navmesh_snap))

            obstacles = []
            if self.dynamic_avoidance_enabled:
                for path, position, radius, velocity in self._iter_dynamic_obstacles():
                    obstacles.append(dict(path=path, pos=position, vel=velocity,
                        radius=self._orca_combined_radius(radius)))
            if not math.isfinite(float(self.orca_time_horizon)) or float(self.orca_time_horizon)<=0.:
                raise RuntimeError('NPC prediction horizon is invalid')
            for obstacle in obstacles:
                if (any(np.asarray(obstacle[key]).shape!=(2,) or not np.isfinite(obstacle[key]).all()
                        for key in ('pos','vel')) or not math.isfinite(float(obstacle['radius']))
                        or float(obstacle['radius'])<0.):
                    raise RuntimeError('NPC prediction input is unknown')
            baseline_margin, _, baseline_closing = self._orca_velocity_margin(
                np.asarray(current_pos[:2]), np.asarray(preferred), obstacles)

            # One complete native estimate snapshot binds every tested candidate,
            # including rejected ones. This does not add sensors or forecasts.
            from oracle_stationary_hold import stationary_hold_snapshot
            config=self._benchmark_occlusion_selector.configuration()
            if (float(self.orca_time_horizon)!=config['stationary_hold_prediction_horizon_seconds']
                    or float(self.orca_clearance_margin)!=config['stationary_hold_clearance_margin_m']):
                raise RuntimeError('Actual native NPC prediction parameters differ from declared policy')
            snapshot=stationary_hold_snapshot(
                carb.settings.get_settings().get('/sage_benchmark/oracle_expected_npc_skel_paths'),
                obstacles,np.asarray(current_pos[:2]),world_time=now,
                horizon=float(self.orca_time_horizon),clearance_margin=float(self.orca_clearance_margin))
            candidate_predictions=[]
            def check_velocity(velocity,mode):
                margin,_,closing=self._orca_velocity_margin(
                    np.asarray(current_pos[:2]),velocity,obstacles)
                if not math.isfinite(margin) or not isinstance(closing,(bool,np.bool_)):
                    raise RuntimeError('NPC clearance is unknown')
                eligible=bool(margin>=0. and not closing) if mode!='native_relative' else bool(
                    not obstacles or (margin>=baseline_margin-1e-6 and (not closing or baseline_closing)))
                candidate_predictions.append(dict(mode=mode,velocity_world_mps=velocity.tolist(),
                    minimum_predicted_margin_m=float(margin),closing=bool(closing),eligible=eligible))
                return eligible

            def admissible_velocity(velocity):
                return check_velocity(velocity,'native_relative')

            def absolute_velocity_admissible(velocity):
                return check_velocity(velocity,'preferred_blocked_absolute')

            def blocked_hold_admissible(velocity):
                if float(np.linalg.norm(velocity))>1e-12:
                    raise RuntimeError('Blocked hold requested nonzero velocity')
                return check_velocity(velocity,'blocked_stationary_diagnostic')

            stationary_hold_evidence=None
            def stationary_hold_admissible(velocity):
                nonlocal stationary_hold_evidence
                if float(np.linalg.norm(velocity))>1e-12:
                    raise RuntimeError('Stationary fallback requested a nonzero velocity')
                eligible=check_velocity(velocity,'stationary_absolute')
                result=candidate_predictions[-1]
                stationary_hold_evidence=dict(obstacle_count=len(obstacles),
                    minimum_predicted_margin_m=result['minimum_predicted_margin_m'],closing=result['closing'],
                    eligible=eligible,horizon_seconds=float(self.orca_time_horizon),
                    velocity_world_mps=velocity.tolist(),snapshot=snapshot)
                return eligible

            forward, left = self._forward_left_vectors(yaw)
            viewpoint_record=None
            if carb.settings.get_settings().get('/sage_benchmark/oracle_viewpoint'):
                from oracle_viewpoint import choose,CONFIG as VIEWPOINT_CONFIG
                path_calls=[];native_routes=[]
                def vp_path(start,end):
                    valid=navmesh_geometry.path_is_valid(start,end)
                    path_calls.append(dict(navmesh_geometry.last_path_diagnostic))
                    return valid
                def vp_plan(start,end):
                    projected=[navmesh_geometry._project(x) for x in (start,end)]
                    q=dict(start=start.tolist(),end=end.tolist(),projected=[None if x is None else x.tolist() for x in projected],points=None)
                    native_routes.append(q)
                    if any(x is None for x in projected) or any(np.linalg.norm(x[:2]-y[:2])>navmesh_geometry.endpoint_snap for x,y in zip(projected,(start,end))):return None
                    native=self.navmesh.query_shortest_path(module.carb.Float3(*map(float,projected[0])),module.carb.Float3(*map(float,projected[1])),agent_radius=float(self.my_radius),agent_height=.5)
                    if native is None:return None
                    q['points']=[[float(x[i]) for i in range(3)] for x in native.get_points()]
                    return q['points']
                safety_records=[]
                def vp_safe(velocity):
                    margin,_,closing=self._orca_velocity_margin(np.asarray(current_pos[:2]),velocity,obstacles)
                    if not math.isfinite(margin):raise RuntimeError('Viewpoint NPC margin unknown')
                    safe=bool(margin>=0. and not closing)
                    safety_records.append(dict(velocity=velocity.tolist(),margin=float(margin),closing=bool(closing),safe=safe))
                    return safe
                goal=getattr(self,'_benchmark_viewpoint_goal',None)
                last=getattr(self,'_benchmark_viewpoint_replan_time',-100.)
                replan=goal is None or now-last>=VIEWPOINT_CONFIG['replan_seconds']
                old_preferred=np.asarray(preferred).copy()
                camera_matrix=UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode(timecode))
                basis={key:[float(v) for v in camera_matrix.TransformDir(Gf.Vec3d(*axis))] for key,axis in [('look',(0,0,-1)),('right',(1,0,0)),('up',(0,1,0))]}
                for key in ('look','right','up'):
                    norm=float(np.linalg.norm(basis[key]))
                    if not math.isfinite(norm) or norm<=0:raise RuntimeError('Invalid actual camera basis')
                    basis[key]=(np.asarray(basis[key])/norm).tolist()
                focal=float(camera.GetAttribute('focalLength').Get(Usd.TimeCode(timecode)))
                basis['hfov_rad']=2.*math.atan(float(camera.GetAttribute('horizontalAperture').Get(Usd.TimeCode(timecode)))/(2.*focal))
                basis['vfov_rad']=2.*math.atan(float(camera.GetAttribute('verticalAperture').Get(Usd.TimeCode(timecode)))/(2.*focal))
                preferred,viewpoint_record=choose(position=current_pos,eye=camera_eye,target=target,velocity=target_velocity,
                    preferred=preferred,forward=forward,left=left,forward_limit=float(self.forward_velocity),lateral_limit=float(self.lateral_velocity),
                    too_close=self._last_state=='TOO_CLOSE',visible=True,goals=None if replan else [goal],camera=basis,
                    path=vp_path,plan=vp_plan,ray=ray_blocked,safe=vp_safe)
                self._benchmark_viewpoint_goal=viewpoint_record['selected_goal']
                if replan:self._benchmark_viewpoint_replan_time=now
                viewpoint_record=dict(decision=viewpoint_record,geometry=path_calls,native_routes=native_routes,safety=safety_records,
                    observation_frame=self._benchmark_visual_decision['observation_frame'],world_time=now,
                    actual_camera_matrix=[[float(camera_matrix[i][j]) for j in range(4)] for i in range(4)],
                    actual_camera_parameters=dict(focal_length=focal,horizontal_aperture=float(camera.GetAttribute('horizontalAperture').Get(Usd.TimeCode(timecode))),vertical_aperture=float(camera.GetAttribute('verticalAperture').Get(Usd.TimeCode(timecode)))),
                    actual_camera_basis=basis,input_preferred=old_preferred.tolist(),target_pose_source='same_visible_observation_history',camera_height_preserved=True)
                baseline_margin,_,baseline_closing=self._orca_velocity_margin(np.asarray(current_pos[:2]),preferred,obstacles)
            selected, diagnostic = self._benchmark_occlusion_selector.select(preferred,
                current_position=current_pos, camera_eye_world=camera_eye,
                target_position=target, target_velocity=target_velocity,
                forward=forward, left=left, forward_limit=float(self.forward_velocity),
                lateral_limit=float(self.lateral_velocity), now=now, allow_navigation=True,
                too_close=self._last_state=='TOO_CLOSE', allow_lateral=allow_lateral,
                path_is_valid=navmesh_geometry.path_is_valid, ray_blocked=ray_blocked,
                admissible_velocity=admissible_velocity,
                stationary_hold_admissible=stationary_hold_admissible,
                absolute_velocity_admissible=absolute_velocity_admissible,
                blocked_hold_admissible=blocked_hold_admissible)
            if diagnostic.get('state')=='known_blocked_hold':
                diagnostic['blocked_hold']['strict_stationary_path']=navmesh_geometry.last_path_diagnostic
            diagnostic['viewpoint_planning']=viewpoint_record
            diagnostic.update(history=history_diagnostic, camera_eye_world=camera_eye.tolist(),
                camera_prim_path=str(camera.GetPath()), applied_before_native_motion_projection=True,
                target_pose_source='fresh_observation_gated_privileged_pose_history',
                current_position_world=list(map(float,current_pos)), observed_target_position_world=target.tolist(),
                preferred_velocity_world_mps=list(map(float,preferred)),
                selected_velocity_world_mps=list(map(float,selected)),
                too_close=self._last_state=='TOO_CLOSE',allow_lateral=allow_lateral,
                forward_world=forward.tolist(),left_world=left.tolist(),
                forward_limit_mps=float(self.forward_velocity),lateral_limit_mps=float(self.lateral_velocity),
                navmesh_geometry=navmesh_geometry.configuration(),
                npc_constraint=dict(obstacle_count=len(obstacles),baseline_margin_m=baseline_margin,
                                    baseline_closing=baseline_closing,
                                    stationary_hold=stationary_hold_evidence,
                                    snapshot=snapshot,candidate_predictions=candidate_predictions))
            selected_margin, _, selected_closing = self._orca_velocity_margin(np.asarray(current_pos[:2]),selected,obstacles)
            diagnostic['npc_constraint'].update(selected_margin_m=selected_margin,selected_closing=selected_closing)
            self._benchmark_occlusion_diagnostic = diagnostic
            return np.asarray(selected, dtype=np.float32)
        except Exception as error:
            self._benchmark_occlusion_diagnostic = dict(state='runtime_geometry_error_preferred',
                private_oracle_only=True, modified=False,
                geometry_error=type(error).__name__+': '+str(error))
            return preferred
    def on_play(self):
        if not getattr(self, '_benchmark_initialized', False):
            super().on_play()
            if carb.settings.get_settings().get('/sage_benchmark/oracle_visual_guard'):
                # Start retreat before a near crossing drives the person out of
                # the RGB field of view. This changes only the debug controller.
                self.safe_dis_min = VISUAL_ORACLE_CONTROL['safe_distance_min_m']
                self.safe_dis_max = VISUAL_ORACLE_CONTROL['safe_distance_max_m']
                self.too_close_distance = VISUAL_ORACLE_CONTROL['too_close_distance_m']
            self._benchmark_initialized = True
            self._benchmark_physics_time = World.instance().current_time
            import tracking_episode_collection_camera_only as adapter
            adapter.collector._benchmark_oracle_runtime = self

    def on_update(self, current_time, delta_time):
        settings = carb.settings.get_settings()
        guard = bool(settings.get('/sage_benchmark/oracle_visual_guard'))
        if guard and not getattr(self, '_benchmark_initialized', False):
            self.on_play()
        if settings.get('/sage_benchmark/annotation_frozen'):
            return
        if guard:
            # The benchmark advances this optional controller once after each
            # physics substep; render callback ordering cannot repeat a command.
            return
        self._advance_control(current_time)

    def advance_from_benchmark(self, current_time):
        self._advance_control(current_time)

    def _advance_control(self, current_time):
        if not getattr(self, '_benchmark_initialized', False):
            self.on_play()
        now = World.instance().current_time
        elapsed = now - getattr(self, '_benchmark_physics_time', now)
        self._benchmark_physics_time = now
        if elapsed > 0:
            settings = carb.settings.get_settings()
            self._benchmark_visual_gate_active = bool(settings.get('/sage_benchmark/oracle_visual_guard'))
            if self._benchmark_visual_gate_active:
                if not hasattr(self, '_benchmark_visual_gate'):
                    self._benchmark_visual_gate = OracleVisualGate(search_yaw_rps=VISUAL_ORACLE_CONTROL['search_yaw_rps'], hfov_degrees=float(settings.get('/sage_benchmark/rgb_hfov_degrees')))
                attr = self.follower_prim.GetAttribute('sage:oracle_visual:observation')
                snapshot = json.loads(attr.Get()) if attr and attr.Get() else None
                decision = self._benchmark_visual_gate.decide(snapshot, now)
                phase_journal.context(observation_frame=decision['observation_frame'], world_time=float(now), dt=float(elapsed), reason=decision['reason'])
                phase_journal.emit('visual_decision')
                self._benchmark_target_pose_queries = 0
                previously_allowed = getattr(self, '_benchmark_navigation_allowed', False)
                self._benchmark_navigation_allowed = decision['allow_navigation']
                self._benchmark_visual_decision = decision
                self._benchmark_control_dt = elapsed
                self._benchmark_occlusion_diagnostic = None
                self._benchmark_route_diagnostic = None
                self._benchmark_route_progress_calls = []
                self._benchmark_visible_detour_record=None
                decision['visible_detour']=None
                if decision['allow_navigation']:
                    if not previously_allowed:
                        self._benchmark_observed_pose_history = []
                        self._benchmark_viewpoint_goal = None
                        self._benchmark_observed_pose_time = None
                        self.cached_path = []
                        self.cached_waypoint_idx = 0
                        self.last_target_pos = None
                        self._current_nav_waypoint = None
                        self._recovery_waypoint = None
                        self._recovery_until = 0.0
                        self._stuck_elapsed = 0.0
                        self.target_pos_history.clear()
                        self._prev_target_motion_pos = None
                        self.prev_body_action[:] = 0.0
                    phase_journal.emit('visible_native_begin')
                    if settings.get('/sage_benchmark/oracle_occlusion_aware'):
                        from oracle_visible_detour import build_visible_update
                        update,self._benchmark_visible_detour_identity=build_visible_update(module.FollowerBehavior.on_update)
                        update(self,now,elapsed)
                        record=self._benchmark_visible_detour_record
                        if record is None:raise RuntimeError('Visible detour precheck did not run')
                        if record['mode'] not in ('known_unavailable_hold','verified_route_standoff_hold'):
                            if record['mode']=='verified_detour' and not record['body_geometry_reused']:
                                raise RuntimeError('Native motion did not consume verified detour')
                            record['completed']=True
                    else:
                        super().on_update(now, elapsed)
                    phase_journal.emit('visible_native_end')
                    if settings.get('/sage_benchmark/oracle_memory_recovery'):
                        phase_journal.emit('visible_memory_capture_begin')
                        self._capture_visible_memory(decision,now)
                        phase_journal.emit('visible_memory_capture_end')
                else:
                    if settings.get('/sage_benchmark/oracle_memory_recovery'):
                        phase_journal.emit('hidden_memory_begin')
                        self._advance_memory_recovery(decision,now,elapsed)
                        phase_journal.emit('hidden_memory_end')
                    else:
                        self._search_without_translation(decision, elapsed)
                decision['applied_world_time'] = now
                decision['applied_dt'] = elapsed
                decision['target_pose_queries'] = self._benchmark_target_pose_queries
                if settings.get('/sage_benchmark/oracle_occlusion_aware'):
                    decision['occlusion_avoidance'] = self._benchmark_occlusion_diagnostic
                    decision['route_follow'] = self._benchmark_route_diagnostic
                    decision['route_progress_calls'] = self._benchmark_route_progress_calls
                phase_journal.emit('decision_publication_begin')
                value = json.dumps(decision, allow_nan=False)
                for name in ('last_decision',):
                    diagnostic_attr = self.follower_prim.GetAttribute('sage:oracle_visual:'+name)
                    if not diagnostic_attr:
                        diagnostic_attr = self.follower_prim.CreateAttribute('sage:oracle_visual:'+name, Sdf.ValueTypeNames.String, custom=True)
                    diagnostic_attr.Set(value)
                phase_journal.emit('decision_publication_end')
            else:
                super().on_update(current_time, elapsed)
            prim = omni.usd.get_context().get_stage().GetPrimAtPath(str(self.prim_path))
            diagnostic = getattr(self, '_benchmark_retreat_guard_diagnostics', {})
            values = dict(changes=getattr(self, '_benchmark_retreat_guard_count', 0),
                          state=getattr(self, '_last_state', 'UNKNOWN'),
                          reason=diagnostic.get('reason', 'not_triggered'),
                          approachBefore=diagnostic.get('approach_before_mps'),
                          approachAfter=diagnostic.get('approach_after_mps'))
            for name, value in values.items():
                if value is None:
                    continue
                kind = Sdf.ValueTypeNames.String if isinstance(value,str) else Sdf.ValueTypeNames.Int if isinstance(value,int) else Sdf.ValueTypeNames.Double
                attribute = prim.GetAttribute('sage:oracle_retreat:'+name)
                if not attribute:
                    attribute = prim.CreateAttribute('sage:oracle_retreat:'+name, kind, custom=True)
                attribute.Set(value)
