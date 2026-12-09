"""Private observer framing for robot and humans; never a policy sensor.

Group visibility rays differ from InspectionCamera's six robot-body rays.
Projection checks include approximate human and robot extent, not exact meshes.
"""
import itertools
import math

import numpy as np


class HumanInspectionCamera:
    HFOV_DEGREES = 81.0
    ASPECT_RATIO = 4.0 / 3.0
    FRAME_MARGIN_FRACTION = 0.12

    def __init__(self, max_position_speed_mps=2.0,
                 max_orientation_speed_deg_s=35.0, switch_delay_seconds=.6,
                 minimum_candidate_hold_seconds=1.0):
        values = (max_position_speed_mps, max_orientation_speed_deg_s,
                  switch_delay_seconds, minimum_candidate_hold_seconds)
        if (not all(math.isfinite(float(value)) for value in values)
                or max_position_speed_mps <= 0 or max_orientation_speed_deg_s <= 0
                or switch_delay_seconds < 0 or minimum_candidate_hold_seconds < 0):
            raise ValueError('Invalid observer camera rate or candidate hold limits')
        self.max_position_speed_mps = float(max_position_speed_mps)
        self.max_orientation_speed_deg_s = float(max_orientation_speed_deg_s)
        self.switch_delay_seconds = float(switch_delay_seconds)
        self.minimum_candidate_hold_seconds = float(minimum_candidate_hold_seconds)
        self.index = 0
        self.eye = None
        self.look = None
        self._yaw = self._pitch = None
        self._orientation = None
        self._elapsed = 0.
        self._last_switch = 0.
        self._pending_index = None
        self._pending_since = 0.
        self._anchor_yaw = None
        # Ten indices preserve the existing observer diagnostics contract.
        self.options = [
            (0.0, 2.5, 3.5), (0.0, 1.8, 4.0), (0.0, 3.0, 3.0),
            (math.pi / 4, 2.5, 3.5), (-math.pi / 4, 2.5, 3.5),
            (math.pi / 2, 2.5, 3.5), (-math.pi / 2, 2.5, 3.5),
            (math.pi, 2.5, 3.5), (3 * math.pi / 4, 3.0, 2.5),
            (-3 * math.pi / 4, 3.0, 2.5),
        ]

    @classmethod
    def _projection(cls, eye, look, points):
        direction = look - eye
        direction = direction / np.linalg.norm(direction)
        right = np.cross(direction, np.array([0.0, 0.0, 1.0]))
        right = right / np.linalg.norm(right)
        up = np.cross(right, direction)
        relative = points - eye
        depth = relative @ direction
        if np.any(depth <= 0.01):
            return False, math.inf
        horizontal_tangent = math.tan(math.radians(cls.HFOV_DEGREES / 2))
        vertical_tangent = horizontal_tangent / cls.ASPECT_RATIO
        horizontal = np.abs(relative @ right) / (depth * horizontal_tangent)
        vertical = np.abs(relative @ up) / (depth * vertical_tangent)
        extent = float(max(np.max(horizontal), np.max(vertical)))
        return extent <= 1.0 - 2.0 * cls.FRAME_MARGIN_FRACTION, extent

    @staticmethod
    def _basis(yaw, pitch):
        """Match SetLookAt's fixed world Z-up camera basis; avoid pole flips."""
        forward = np.array([math.cos(pitch)*math.cos(yaw),
                            math.cos(pitch)*math.sin(yaw), math.sin(pitch)])
        right = np.cross(forward, np.array([0., 0., 1.]))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        return forward, np.column_stack((right, up, -forward))

    @staticmethod
    def _rotation_degrees(before, after):
        cosine = (float(np.trace(before.T @ after))-1.)/2.
        return math.degrees(math.acos(max(-1., min(1., cosine))))

    def _stable_candidate(self, candidates, best):
        if self.eye is None:
            self.index = best['index']
            self._last_switch = self._elapsed
            return best, False
        current = candidates[self.index]
        # A transient one-frame ray improvement cannot change the destination.
        # Equal-visibility alternatives remain on the current side of the scene.
        improvement = not current['fits'] or best['score']+25. < current['score']
        if best['index'] == self.index or not improvement:
            self._pending_index = None
            return current, False
        if self._pending_index != best['index']:
            self._pending_index = best['index']
            self._pending_since = self._elapsed
        pending = self._elapsed-self._pending_since
        held = self._elapsed-self._last_switch
        if (pending+1e-12 >= self.switch_delay_seconds
                and held+1e-12 >= self.minimum_candidate_hold_seconds):
            self.index = best['index']
            self._last_switch = self._elapsed
            self._pending_index = None
            return best, True
        return current, False

    def _continuous_pose(self, desired_eye, desired_focus, dt, path_blocked=None):
        first = self.eye is None
        previous_eye = None if first else self.eye.copy()
        previous_orientation = self._orientation
        eye = desired_eye.copy()
        position_limited = False
        camera_path_blocked = False
        path_probe_start = path_probe_end = None
        if not first:
            delta = desired_eye-previous_eye
            distance = float(np.linalg.norm(delta))
            limit = self.max_position_speed_mps*dt
            if distance > limit:
                eye = previous_eye+delta*(limit/distance)
                position_limited = True
            travel = eye-previous_eye
            travel_distance = float(np.linalg.norm(travel))
            if path_blocked is not None and travel_distance > 1e-8:
                # Visibility improvements cannot move the observer through a
                # wall. Probe a short margin beyond the bounded next position.
                # Holding the eye is preferable to a cut or a wall crossing.
                probe = eye + travel*(.25/travel_distance)
                path_probe_start, path_probe_end = previous_eye.tolist(), probe.tolist()
                camera_path_blocked = bool(path_blocked(previous_eye, probe))
                if camera_path_blocked:
                    eye = previous_eye.copy()
        vector = desired_focus-eye
        look_distance = float(np.linalg.norm(vector))
        if look_distance < 1e-8:
            desired_yaw = self._yaw if self._yaw is not None else 0.
            desired_pitch = self._pitch if self._pitch is not None else 0.
            look_distance = 1.
        else:
            horizontal = float(np.linalg.norm(vector[:2]))
            desired_yaw = math.atan2(vector[1], vector[0]) if horizontal > 1e-8 else self._yaw if self._yaw is not None else 0.
            # Fixed Z-up at a vertical pole is singular. Keep the actual optical
            # axis away from it so small forward changes cannot roll by 180 deg.
            desired_pitch = max(-math.radians(75.), min(math.radians(75.),
                                                       math.atan2(vector[2], horizontal)))
        orientation_limited = False
        if first:
            self._yaw, self._pitch = desired_yaw, desired_pitch
        else:
            yaw_delta = (desired_yaw-self._yaw+math.pi)%(2*math.pi)-math.pi
            pitch_delta = desired_pitch-self._pitch
            # The SO(3) distance is at most this yaw+pitch path length. Scaling
            # it bounds the full Z-up orientation, not just its forward vector.
            path_angle = abs(yaw_delta)+abs(pitch_delta)
            allowed = math.radians(self.max_orientation_speed_deg_s)*dt
            scale = min(1., allowed/path_angle) if path_angle > 0 else 1.
            self._yaw += yaw_delta*scale
            self._pitch += pitch_delta*scale
            orientation_limited = scale < 1.
        forward, orientation = self._basis(self._yaw, self._pitch)
        look = eye+forward*look_distance
        step_m = None if first else float(np.linalg.norm(eye-previous_eye))
        rotation_deg = None if first else self._rotation_degrees(previous_orientation, orientation)
        self.eye, self.look, self._orientation = eye.copy(), look.copy(), orientation
        return eye, look, dict(
            continuity_first_frame=first, observation_dt_seconds=dt,
            position_step_m=step_m, world_orientation_change_degrees=rotation_deg,
            position_rate_mps=None if first else step_m/dt,
            world_orientation_rate_deg_s=None if first else rotation_deg/dt,
            max_position_speed_mps=self.max_position_speed_mps,
            max_orientation_speed_deg_s=self.max_orientation_speed_deg_s,
            position_rate_limited=position_limited,
            orientation_rate_limited=orientation_limited,
            actual_eye_world=eye.tolist(), actual_look_world=look.tolist(),
            actual_forward_world=forward.tolist(),
            actual_camera_rotation_matrix=orientation.tolist(),
            continuity_priority='motion_before_visibility',
            transition_occlusion_allowed=True,
            camera_travel_geometry_check=path_blocked is not None,
            camera_path_blocked=camera_path_blocked,
            camera_path_probe_start_world=path_probe_start,
            camera_path_probe_end_world=path_probe_end,
            camera_path_margin_m=.25 if path_blocked is not None else None)

    def choose(self, robot_center, yaw, blocked, human_positions, dt=.05,
               primary_human_name=None):
        if not math.isfinite(yaw):
            raise ValueError("yaw must be finite")
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Observation dt must be positive and finite')
        if self.eye is not None:
            self._elapsed += dt
        if self._anchor_yaw is None:
            self._anchor_yaw = float(yaw)
        robot = np.asarray(robot_center, dtype=float)
        humans = {name: np.asarray(position, dtype=float)
                  for name, position in sorted(human_positions.items())}
        if robot.shape != (3,) or not np.all(np.isfinite(robot)):
            raise ValueError("robot_center must contain three finite coordinates")
        if any(position.shape != (3,) or not np.all(np.isfinite(position))
               for position in humans.values()):
            raise ValueError("All human positions must contain three finite coordinates")
        if primary_human_name is not None and primary_human_name not in humans:
            raise ValueError('Primary observer human is absent from the recorded human positions')
        framing_humans = ({primary_human_name: humans[primary_human_name]}
                          if primary_human_name is not None else humans)
        floor = min((float(position[2]) for position in framing_humans.values()),
                    default=float(robot[2] - 0.35))
        # Foot/head/shoulder envelopes make root-only framing insufficient.
        framing_points = []
        for position in framing_humans.values():
            for dx, dy, dz in itertools.product((-0.35, 0.35), (-0.35, 0.35), (0.0, 1.85)):
                framing_points.append(position + [dx, dy, dz])
        for dx, dy, dz in itertools.product((-0.4, 0.4), (-0.3, 0.3), (-0.3, 0.3)):
            point = robot + [dx, dy, dz]
            point[2] = max(floor, point[2])
            framing_points.append(point)
        points = np.asarray(framing_points)
        look = (points.min(axis=0) + points.max(axis=0)) / 2

        pairs = [(float(np.linalg.norm(a[1][:2] - b[1][:2])), a[0], b[0])
                 for a, b in itertools.combinations(humans.items(), 2)]
        minimum_pair = min(pairs, default=None)
        # Target-centric inspection excludes NPCs from camera optimization, not
        # from scene rendering or the independently retained all-human audit.
        # Legacy mode still frames all humans and samples the nearest pair.
        if primary_human_name is not None:
            sampled_names = [primary_human_name]
        elif minimum_pair:
            sampled_names = [minimum_pair[1], minimum_pair[2]]
        else:
            sampled_names = list(humans)
        targets = [robot.copy(), robot + [0.0, 0.0, 0.2]]
        for name in sampled_names:
            targets.extend([humans[name] + [0.0, 0.0, 1.05],
                            humans[name] + [0.0, 0.0, 1.65]])
        while len(targets) < 6:
            if sampled_names:
                targets.extend([humans[sampled_names[0]] + [0.0, 0.0, 1.05],
                                humans[sampled_names[0]] + [0.0, 0.0, 1.65]])
            else:
                targets.append(targets[len(targets) % 2].copy())
        targets = targets[:6]
        ray_semantics = ('group6: robot_body_2_and_selected_humans_chest_head_4'
                         if len(sampled_names) >= 2 else
                         'group6: robot_body_2_and_single_human_chest_head_4_repeated'
                         if sampled_names else 'robot6: repeated_body_points_without_humans')

        def count(eye):
            return sum(bool(blocked(eye, target)) for target in targets)

        candidates = []
        for index, (angle, height, initial_distance) in enumerate(self.options):
            # A robot turning in place is not a request to orbit the group.
            # Candidate bearings stay in the initial world frame thereafter.
            direction = np.array([math.cos(self._anchor_yaw + angle),
                                  math.sin(self._anchor_yaw + angle), 0.0])
            distance = initial_distance
            # Move backward, never move subjects, until projection fits.
            for _ in range(40):
                eye = np.array([look[0], look[1], floor + height]) - direction * distance
                fits, extent = self._projection(eye, look, points)
                if fits:
                    break
                distance *= 1.15
            hits = count(eye)
            score = 100 * hits + 0.2 * index + (0 if index == self.index else 1.0)
            candidates.append(dict(index=index, eye=eye, hits=hits, fits=fits,
                                   extent=extent, distance=distance, score=score))
        fitting = [candidate for candidate in candidates if candidate['fits']]
        if not fitting:
            raise RuntimeError("Could not frame human group from any observer candidate")
        best = min(fitting, key=lambda candidate: candidate['score'])
        chosen, switched = self._stable_candidate(candidates, best)
        eye, actual_look, continuity = self._continuous_pose(chosen['eye'], look, dt,
                                                          blocked if primary_human_name is not None else None)
        fits, extent = self._projection(eye, actual_look, points)
        selected_hits = count(eye)
        return eye, actual_look, dict(
            selected_index=self.index,
            desired_candidate_index=best['index'],
            anchor_yaw_rad=self._anchor_yaw,
            anchor_yaw_degrees=math.degrees(self._anchor_yaw),
            candidate_bearing_frame='world_xy_initial_robot_yaw_anchor',
            active_candidate_bearing_world_rad=self._anchor_yaw+self.options[self.index][0],
            desired_candidate_bearing_world_rad=self._anchor_yaw+self.options[best['index']][0],
            active_candidate_switched=switched,
            pending_candidate_index=self._pending_index,
            pending_candidate_seconds=0. if self._pending_index is None else self._elapsed-self._pending_since,
            switch_delay_seconds=self.switch_delay_seconds,
            minimum_candidate_hold_seconds=self.minimum_candidate_hold_seconds,
            desired_eye_world=chosen['eye'].tolist(), desired_focus_world=look.tolist(),
            best_candidate_eye_world=best['eye'].tolist(),
            default_blocked_rays=candidates[0]['hits'],
            selected_blocked_rays=selected_hits,
            ray_count=6,
            eye=eye.tolist(),
            all_candidates_occluded=all(candidate['hits'] > 0 for candidate in candidates),
            visibility_ray_semantics=ray_semantics,
            visibility_human_names=sampled_names,
            visibility_subject_points_world=[target.tolist() for target in targets],
            framing_subject_points_world=points.tolist(),
            framing_subject_human_names=list(framing_humans),
            framing_scope='robot_and_target' if primary_human_name is not None else 'robot_and_all_humans',
            primary_human_name=primary_human_name,
            all_human_names=list(humans),
            focus_world=actual_look.tolist(),
            horizontal_fov_degrees=self.HFOV_DEGREES,
            aspect_ratio=self.ASPECT_RATIO,
            frame_margin_fraction=self.FRAME_MARGIN_FRACTION,
            framing_fits=bool(fits),
            max_abs_projected_ndc=extent if math.isfinite(extent) else None,
            camera_horizontal_distance_m=float(np.linalg.norm(eye[:2] - actual_look[:2])),
            smoothing_applied=not continuity['continuity_first_frame'],
            min_pair_distance_m=minimum_pair[0] if minimum_pair else None,
            nearest_pair_names=list(minimum_pair[1:]) if minimum_pair else [],
            projection_extent_is_approximate=True,
            **continuity,
        )


def _fixed_subjects(robot_center, human_positions, primary_human_name):
    """Approximate subject envelopes/rays; NPCs remain in the rendered scene."""
    robot = np.asarray(robot_center, dtype=float)
    humans = {name: np.asarray(value, dtype=float) for name,value in sorted(human_positions.items())}
    if robot.shape != (3,) or not np.isfinite(robot).all():
        raise ValueError('Fixed observer requires a finite three-coordinate robot position')
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in humans.values()):
        raise ValueError('Fixed observer requires finite three-coordinate human positions')
    if primary_human_name is not None and primary_human_name not in humans:
        raise ValueError('Primary fixed observer human is absent')
    framing = {primary_human_name:humans[primary_human_name]} if primary_human_name is not None else humans
    floor = min((float(value[2]) for value in framing.values()),default=float(robot[2]-.35))
    points = [position+[dx,dy,dz] for position in framing.values()
              for dx,dy,dz in itertools.product((-.35,.35),(-.35,.35),(0.,1.85))]
    for dx,dy,dz in itertools.product((-.4,.4),(-.3,.3),(-.3,.3)):
        point = robot+[dx,dy,dz]; point[2] = max(floor,point[2]); points.append(point)
    pairs = [(float(np.linalg.norm(a[1][:2]-b[1][:2])),a[0],b[0])
             for a,b in itertools.combinations(humans.items(),2)]
    pair = min(pairs,default=None)
    names = [primary_human_name] if primary_human_name is not None else list(pair[1:]) if pair else list(humans)
    rays = [robot.copy(),robot+[0.,0.,.2]]
    for name in names:
        rays.extend([humans[name]+[0.,0.,1.05],humans[name]+[0.,0.,1.65]])
    while len(rays)<6:
        if names:
            rays.extend([humans[names[0]]+[0.,0.,1.05],humans[names[0]]+[0.,0.,1.65]])
        else:
            rays.append(rays[len(rays)%2].copy())
    semantics = ('group6: robot_body_2_and_selected_humans_chest_head_4' if len(names)>=2 else
                 'group6: robot_body_2_and_single_human_chest_head_4_repeated' if names else
                 'robot6: repeated_body_points_without_humans')
    return np.asarray(points),rays[:6],list(framing),list(humans),names,pair,semantics


class FixedHumanInspectionCamera:
    """One immutable world pose and frustum, independent of episode motion.

    Pose selection may use complete trajectories only for private inspection.
    This class never changes its pose/FOV in response to subjects or occlusion.
    Instantiate two cameras to record two simultaneous fixed views; no switch.
    """
    def __init__(self, eye_world, look_world, hfov_degrees=110.,
                 aspect_ratio=4./3., frame_margin_fraction=.12, camera_id='fixed0'):
        eye,look = np.array(eye_world,dtype=float),np.array(look_world,dtype=float)
        if eye.shape != (3,) or look.shape != (3,) or not np.isfinite(eye).all() or not np.isfinite(look).all():
            raise ValueError('Fixed camera eye/look must each contain three finite coordinates')
        if (not all(math.isfinite(float(v)) for v in (hfov_degrees,aspect_ratio,frame_margin_fraction))
                or not 0<hfov_degrees<180 or aspect_ratio<=0 or not 0<=frame_margin_fraction<.5):
            raise ValueError('Invalid fixed camera frustum')
        forward = look-eye
        if np.linalg.norm(forward)<1e-8 or np.linalg.norm(forward[:2])<1e-8:
            raise ValueError('Fixed camera requires a nondegenerate Z-up look direction')
        forward /= np.linalg.norm(forward)
        right = np.cross(forward,[0.,0.,1.]); right /= np.linalg.norm(right)
        up = np.cross(right,forward)
        self._eye,self._look = tuple(eye),tuple(look)
        self._forward,self._right,self._up = forward,right,up
        self._rotation = np.column_stack((right,up,-forward))
        self._hfov,self._aspect,self._margin = float(hfov_degrees),float(aspect_ratio),float(frame_margin_fraction)
        self.camera_id = str(camera_id)
        self._observed = False

    @property
    def HFOV_DEGREES(self):
        return self._hfov

    @property
    def ASPECT_RATIO(self):
        return self._aspect

    @property
    def FRAME_MARGIN_FRACTION(self):
        return self._margin

    @property
    def eye(self):
        return np.array(self._eye)

    @property
    def look(self):
        return np.array(self._look)

    def _projection(self, points):
        relative = np.asarray(points)-self.eye
        depth = relative@self._forward
        if np.any(depth<=.01):
            return False,math.inf
        horizontal = math.tan(math.radians(self._hfov/2))
        vertical = horizontal/self._aspect
        extent = float(max(np.max(np.abs(relative@self._right)/(depth*horizontal)),
                           np.max(np.abs(relative@self._up)/(depth*vertical))))
        return extent<=1.-2.*self._margin,extent

    def choose(self, robot_center, yaw, blocked, human_positions, dt=.05,
               primary_human_name=None):
        dt = float(dt)
        if not math.isfinite(dt) or dt<=0 or not math.isfinite(yaw):
            raise ValueError('Fixed observer dt and yaw must be finite, with positive dt')
        points,rays,framing_names,all_names,names,pair,semantics = _fixed_subjects(robot_center,human_positions,primary_human_name)
        first = not self._observed
        self._observed = True
        fits,extent = self._projection(points)
        hits = None if blocked is None else sum(bool(blocked(self.eye,target)) for target in rays)
        bearing = math.atan2(self._forward[1],self._forward[0])
        eye,look = self.eye,self.look
        return eye,look,dict(
            mode='fixed_world_scene_camera',camera_id=self.camera_id,
            selected_index=0,desired_candidate_index=0,active_candidate_switched=False,
            pending_candidate_index=None,pending_candidate_seconds=0.,
            candidate_count=1,candidate_bearing_frame='fixed_world_pose',
            anchor_yaw_rad=bearing,anchor_yaw_degrees=math.degrees(bearing),
            active_candidate_bearing_world_rad=bearing,desired_candidate_bearing_world_rad=bearing,
            switch_delay_seconds=None,minimum_candidate_hold_seconds=None,
            desired_eye_world=eye.tolist(),desired_focus_world=look.tolist(),
            best_candidate_eye_world=eye.tolist(),default_blocked_rays=hits,selected_blocked_rays=hits,
            ray_count=6,visibility_geometry_checked=blocked is not None,
            all_candidates_occluded=None if hits is None else hits>0,
            eye=eye.tolist(),focus_world=look.tolist(),actual_eye_world=eye.tolist(),actual_look_world=look.tolist(),
            actual_forward_world=self._forward.tolist(),actual_camera_rotation_matrix=self._rotation.tolist(),
            fixed_eye_world=eye.tolist(),fixed_look_world=look.tolist(),fixed_pose=True,
            horizontal_fov_degrees=self._hfov,aspect_ratio=self._aspect,frame_margin_fraction=self._margin,
            framing_fits=bool(fits),max_abs_projected_ndc=extent if math.isfinite(extent) else None,
            camera_horizontal_distance_m=float(np.linalg.norm(eye[:2]-look[:2])),
            visibility_ray_semantics=semantics,visibility_human_names=names,
            visibility_subject_points_world=[target.tolist() for target in rays],
            framing_subject_points_world=points.tolist(),framing_subject_human_names=framing_names,
            primary_human_name=primary_human_name,all_human_names=all_names,
            framing_scope='robot_and_target' if primary_human_name is not None else 'robot_and_all_humans',
            min_pair_distance_m=pair[0] if pair else None,nearest_pair_names=list(pair[1:]) if pair else [],
            projection_extent_is_approximate=True,smoothing_applied=False,
            continuity_first_frame=first,observation_dt_seconds=dt,
            position_step_m=None if first else 0.,world_orientation_change_degrees=None if first else 0.,
            position_rate_mps=None if first else 0.,world_orientation_rate_deg_s=None if first else 0.,
            max_position_speed_mps=0.,max_orientation_speed_deg_s=0.,
            position_rate_limited=False,orientation_rate_limited=False,
            continuity_priority='immutable_world_pose',transition_occlusion_allowed=True,
            camera_travel_geometry_check=False,camera_path_blocked=False,
            camera_path_probe_start_world=None,camera_path_probe_end_world=None,camera_path_margin_m=None,
            private_observer_only=True,automatic_camera_switching=False)


def evaluate_fixed_camera_candidates(rows, target_name, candidates, blocked=None,
                                     inside_free_position=None):
    """Evaluate fixed poses against a complete recorded trajectory offline.

    `blocked(eye, point)` must be a genuine scene-geometry query if provided.
    `inside_free_position(eye)` must establish a free room interior position,
    not membership in the whole asset AABB. Missing checks remain unknown.
    The result must never be given to a policy as a future observation.
    """
    if not rows:
        raise ValueError('Fixed observer planning requires a nonempty recorded trajectory')
    results = []
    for index,candidate in enumerate(candidates):
        camera = FixedHumanInspectionCamera(candidate['eye_world'],candidate['look_world'],
            hfov_degrees=candidate.get('hfov_degrees',110.),
            aspect_ratio=candidate.get('aspect_ratio',4./3.),
            frame_margin_fraction=candidate.get('frame_margin_fraction',.12),
            camera_id=candidate.get('id','fixed'+str(index)))
        position_ok = None if inside_free_position is None else bool(inside_free_position(camera.eye))
        diagnostics = []
        for row in rows:
            recorded = row.get('observer_camera', {})
            if (recorded.get('framing_scope') == 'robot_and_target'
                    and recorded.get('primary_human_name') == target_name
                    and recorded.get('framing_subject_human_names') == [target_name]):
                # Use the retained renderer-facing body center/envelopes exactly;
                # a robot root pose may have a different Z offset from its body.
                fits,extent = camera._projection(recorded['framing_subject_points_world'])
                hits = None if blocked is None else sum(bool(blocked(camera.eye,np.asarray(point)))
                    for point in recorded['visibility_subject_points_world'])
                diagnostics.append(dict(framing_fits=fits,max_abs_projected_ndc=extent if math.isfinite(extent) else None,
                                        selected_blocked_rays=hits))
            else:
                diagnostics.append(camera.choose(row['robot_position'],0.,blocked,row['pedestrian_positions'],
                                                  primary_human_name=target_name)[2])
        screen = [i for i,d in enumerate(diagnostics) if d['max_abs_projected_ndc'] is not None and d['max_abs_projected_ndc']<=1.]
        margin = [i for i,d in enumerate(diagnostics) if d['framing_fits']]
        extents = [d['max_abs_projected_ndc'] for d in diagnostics]
        results.append(dict(id=camera.camera_id,eye_world=camera.eye.tolist(),look_world=camera.look.tolist(),
            hfov_degrees=camera.HFOV_DEGREES,aspect_ratio=camera.ASPECT_RATIO,
            frame_margin_fraction=camera.FRAME_MARGIN_FRACTION,frames=len(rows),
            screen_framing_frames=len(screen),margin_framing_frames=len(margin),
            outside_screen_frames=len(rows)-len(screen),margin_failed_frames=len(rows)-len(margin),
            maximum_abs_ndc=None if any(value is None for value in extents) else max(extents),
            screen_framing_frame_indices=screen,margin_framing_frame_indices=margin,
            inside_free_position_verified=position_ok,geometry_visibility_verified=blocked is not None,
            any_ray_blocked_frames=None if blocked is None else sum(d['selected_blocked_rays']>0 for d in diagnostics),
            blocked_ray_count=None if blocked is None else sum(d['selected_blocked_rays'] for d in diagnostics),
            rendered_pixel_visibility_verified=False,private_observer_planning_only=True))
    return results


class RobotObliqueInspectionCamera:
    """Robot-bound rear-upper observer. Constant local pose; no viewpoint search."""
    def __init__(self, offset=(-2., 0., 1.8)):
        self.offset=np.asarray(offset,dtype=float)
        if self.offset.shape!=(3,) or not np.isfinite(self.offset).all() or self.offset[0]>=0 or self.offset[2]<=0:
            raise ValueError('Rear observer requires a finite backward, elevated offset')

    def choose(self,robot_center,yaw,blocked,human_positions,dt=.05,primary_human_name=None):
        center=np.asarray(robot_center,dtype=float)
        if center.shape!=(3,) or not np.isfinite(center).all() or not math.isfinite(yaw):
            raise ValueError('Invalid rear observer robot pose')
        c,s=math.cos(yaw),math.sin(yaw)
        x,y,z=self.offset
        world_offset=np.array([c*x-s*y,s*x+c*y,z])
        eye=center+world_offset
        look=center+np.array([.6*c,.6*s,0.])
        return eye,look,dict(mode='robot_bound_rear_upper_fixed_local_pose',eye=eye.tolist(),focus_world=look.tolist(),offset_robot_frame=self.offset.tolist(),world_offset=world_offset.tolist(),robot_yaw_rad=float(yaw),camera_translation_follows_robot=True,camera_rotation_follows_robot_yaw=True,occlusion_repositioning=False,angle_switching=False,private_review_only=True)
