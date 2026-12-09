"""Explicit runtime script: pause/resume must not reset pedestrian commands."""
import carb.settings
import carb
import json
import omni.usd
from pxr import Sdf, Usd, UsdGeom
import omni.anim.people.scripts.character_behavior as people_behavior


class BenchmarkCharacterBehavior(people_behavior.CharacterBehavior):
    def on_init(self):
        super().on_init()
        self._install_path_guard()

    def init_character(self):
        initialized = super().init_character()
        # Native on_update executes the first GoTo immediately after this
        # returns, so install on the newly created manager before that plan.
        self._install_path_guard()
        return initialized

    def _install_path_guard(self):
        if not carb.settings.get_settings().get('/sage_benchmark/native_nav_plan_guard'):
            return
        nav = getattr(self, 'navigation_manager', None)
        if nav is not None and getattr(self, '_guarded_nav_instance', None) is not nav:
            radius = carb.settings.get_settings().get('/sage_benchmark/human_nav_radius')
            if radius is not None and float(radius)!=.5:
                from native_human_path import install_native_human_planner
                self._explicit_human_planner = install_native_human_planner(nav,agent_radius_m=float(radius),behavior=self)
            from native_nav_plan_guard import install_native_nav_plan_guard
            # Authored actor roots use z=0; the baked floor surface can be z=0.1001.
            # Compare path endpoints in that native surface frame, while preserving
            # 5cm XY and target checks and bounding floor offset to 15cm.
            projector = None
            if radius is not None and float(radius) != .5:
                def projector(point):
                    result = nav.navmesh.query_closest_point(
                        carb.Float3(*map(float, point)), agent_radius=float(radius))
                    return None if result is None or result[0] is None else result[0]
            self._native_path_guard = install_native_nav_plan_guard(
                nav, self.get_current_position, endpoint_projector=projector)
            self._guarded_nav_instance = nav

    def _publish_native_navigation(self, current_time, delta_time):
        if not carb.settings.get_settings().get('/sage_benchmark/native_nav_plan_guard'):
            return
        from omni.anim.people.scripts.utils import Utils
        from isaacsim.core.api import World
        import omni.timeline
        import tracking_episode_collection_camera_only as adapter
        diagnostic = dict(callback_time=float(current_time), callback_delta=float(delta_time),
                          world_time=float(World.instance().current_time))
        try:
            command = getattr(self, 'current_command', None)
            nav = getattr(self, 'navigation_manager', None)
            position, rotation = Utils.get_character_transform(self.character)
            diagnostic.update(ag_position=[float(position[i]) for i in range(3)],
                              ag_rotation=[float(rotation[i]) for i in range(4)],
                              command=command.get_command_name() if command is not None else None,
                              command_parameters=list(getattr(command, 'command', [])),
                              goto_index=getattr(command, 'goto_index', None),
                              precomputed_path_replanned=getattr(command, '_sage_precomputed_path_replanned', False),
                              desired_walk_speed=getattr(command, 'desired_walk_speed', None),
                              actual_walk_speed=getattr(command, 'actual_walk_speed', None))
            stage = omni.usd.get_context().get_stage()
            skel = adapter.collector._find_skelroot(stage.GetPrimAtPath(str(self.prim_path)))
            timecode = omni.timeline.get_timeline_interface().get_current_time()*stage.GetTimeCodesPerSecond()
            xyz = UsdGeom.Xformable(skel).ComputeLocalToWorldTransform(Usd.TimeCode(timecode)).ExtractTranslation()
            diagnostic['usd_skel_position'] = [float(xyz[i]) for i in range(3)]
            points = nav.get_path_points() if nav is not None else None
            diagnostic['path_points'] = [[float(point[i]) for i in range(3)] for point in points] if points is not None else None
            goal = nav.get_path_target_pos() if nav is not None else None
            diagnostic['active_goal'] = [float(goal[i]) for i in range(3)] if goal is not None else None
            from omni.anim.people.settings import PeopleSettings
            import math
            diagnostic['arrival_distance_setting_m']=carb.settings.get_settings().get(PeopleSettings.CHARACTER_FINAL_TARGET_DISTANCE)
            planned_goal=(getattr(self,'_native_path_guard',None).diagnostic().get('requested_goal_world')
                          if getattr(self,'_native_path_guard',None) is not None else None)
            diagnostic['planned_goal_world']=planned_goal
            diagnostic['distance_to_planned_goal_xy_m']=(math.dist(diagnostic['ag_position'][:2],planned_goal[:2])
                                                         if planned_goal is not None else None)
            diagnostic['dynamic_avoidance_enabled'] = getattr(nav, 'dynamic_avoidance_enabled', None)
            try:
                graph_points = self.character.get_variable('PathPoints')
                graph_xyz = [[float(point[i]) for i in range(3)] for point in graph_points] if graph_points is not None else None
                diagnostic['ag_path_points'] = graph_xyz
                diagnostic['ag_path_readback_status'] = 'recorded' if graph_xyz is not None else 'unavailable'
                native_xyz = diagnostic['path_points']
                diagnostic['ag_path_matches_native'] = graph_xyz == native_xyz if graph_xyz is not None and native_xyz is not None else None
            except Exception as error:
                diagnostic.update(ag_path_points=None,ag_path_readback_status='error',
                                  ag_path_readback_error=type(error).__name__+': '+str(error),
                                  ag_path_matches_native=None)
            diagnostic['status'] = 'recorded'
        except Exception as error:
            diagnostic.update(status='error', error=type(error).__name__+': '+str(error))
        guard = getattr(self, '_native_path_guard', None)
        diagnostic['path_guard'] = guard.diagnostic() if guard is not None else None
        planner = getattr(self, '_explicit_human_planner', None)
        diagnostic['explicit_human_planner'] = planner.diagnostic() if planner is not None else None
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(str(self.prim_path))
        attr = prim.GetAttribute('sage:native_navigation:diagnostic')
        if not attr:
            attr = prim.CreateAttribute('sage:native_navigation:diagnostic', Sdf.ValueTypeNames.String, custom=True)
        attr.Set(json.dumps(diagnostic, allow_nan=False))

    def on_play(self):
        if not getattr(self, '_benchmark_initialized', False):
            super().on_play()
            self._benchmark_initialized = True
            print('[BenchmarkPeople] Initialized '+str(self.prim_path), flush=True)
        self._install_path_guard()

    def on_update(self, current_time, delta_time):
        settings=carb.settings.get_settings()
        if settings.get('/sage_benchmark/annotation_frozen'):
            return
        human_config=None
        if settings.get('/sage_benchmark/human_avoidance'):
            from human_avoidance import configure_human_only_avoidance
            human_config=configure_human_only_avoidance
            human_config(self,settings.get('/sage_benchmark/human_skel_paths'),settings.get('/sage_benchmark/target_name'),delta_time=delta_time)
        if (settings.get('/sage_benchmark/navigation_recovery')
                and not getattr(self,'_sage_human_avoidance_wait',False)
                and not getattr(self,'_sage_human_avoidance_commit_active',False)):
            if not hasattr(self, '_navigation_recovery'):
                import tracking_episode_collection_camera_only as adapter
                from navigation_recovery import NavigationRecovery
                from npc_clearance import snap_native_navmesh
                c = adapter.collector
                radius = float(settings.get('/sage_benchmark/human_nav_radius') or .5)
                self._navigation_recovery = NavigationRecovery(
                    snap=lambda nm, point:snap_native_navmesh(nm, point, agent_radius=radius),
                    plan=lambda nm, start, goal:c.plan_navmesh_path(nm, start, goal, agent_radius=radius),
                    point_factory=lambda point:carb.Float3(*map(float, point)))
            try:
                diagnostic = self._navigation_recovery.update(self, current_time, delta_time)
            except Exception:
                self._publish_native_navigation(current_time, delta_time)
                raise
            prim = omni.usd.get_context().get_stage().GetPrimAtPath(str(self.prim_path))
            for key, value in diagnostic.items():
                kind = Sdf.ValueTypeNames.String if isinstance(value, str) else Sdf.ValueTypeNames.Int if isinstance(value, int) else Sdf.ValueTypeNames.Double
                attr = prim.GetAttribute('sage:navigation:'+key)
                if not attr:
                    attr = prim.CreateAttribute('sage:navigation:'+key, kind, custom=True)
                attr.Set(value)
        self._install_path_guard()
        try:
            super().on_update(current_time, delta_time)
        finally:
            self._publish_native_navigation(current_time, delta_time)
        command=getattr(self,'current_command',None)
        prim=omni.usd.get_context().get_stage().GetPrimAtPath(str(self.prim_path))
        if human_config:
            diagnostic=human_config(self,settings.get('/sage_benchmark/human_skel_paths'),settings.get('/sage_benchmark/target_name'),delta_time=delta_time)
            from human_avoidance import sync_human_avoidance_graph
            diagnostic=sync_human_avoidance_graph(self,diagnostic)
            if diagnostic.get('wait') and getattr(self,'character',None) is not None:
                self.character.set_variable('Walk',0.)
                self.character.set_variable('Action','None')
                if command is not None and command.get_command_name()=='GoTo':
                    command.actual_walk_speed=0.
                    command.desired_walk_speed=0.
            attr=prim.GetAttribute('sage:human_avoidance:diagnostic')
            if not attr:
                attr=prim.CreateAttribute('sage:human_avoidance:diagnostic',Sdf.ValueTypeNames.String,custom=True)
            attr.Set(json.dumps(diagnostic,allow_nan=False))
        attr=prim.GetAttribute('sage:command:name')
        if not attr:
            attr=prim.CreateAttribute('sage:command:name',Sdf.ValueTypeNames.String,custom=True)
        attr.Set(command.get_command_name() if command is not None else 'None')
