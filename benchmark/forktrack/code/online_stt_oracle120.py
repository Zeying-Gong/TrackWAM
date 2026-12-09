"""One-pass privileged STT follower using live NavMesh and live static rays.

Candidate actions share one tracking objective. Recovery may improve an already
invalid view/distance gradually; actual admission metrics are never relaxed.
"""
import math
import numpy as np
VERSION='online_gt_native_navmesh_stt_v4'
OFFSETS=np.array([[-.15,0,1.1],[.15,0,1.1],[0,-.15,1.1],[0,.15,1.1],[0,0,1.65],[0,0,.75],[0,0,.35]])
def wrap(v):return math.atan2(math.sin(v),math.cos(v))
class OnlineSTTOracle:
    def __init__(self,geometry,route,blocked):
        self.geometry=geometry;self.route=route;self.blocked=blocked;self.previous=None
    def _clear(self,eye,target,yaw):
        clear=0
        for offset in OFFSETS:
            point=target+offset;d=point-eye
            dep=math.cos(yaw)*d[0]+math.sin(yaw)*d[1];side=-math.sin(yaw)*d[0]+math.cos(yaw)*d[1]
            if dep<=0 or abs(side)>=dep*.98 or abs(d[2])>=dep*.98:continue
            blocked=self.blocked(eye,point)
            if not isinstance(blocked,(bool,np.bool_)):raise ValueError('Unknown live static visibility')
            clear+=int(not blocked)
        return clear
    def choose(self,position,yaw,target,timestamp,eye):
        position=np.asarray(position,dtype=float);target=np.asarray(target,dtype=float);eye=np.asarray(eye,dtype=float)
        if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (position,target,eye)) or not math.isfinite(yaw+timestamp):raise ValueError('Finite live state required')
        velocity=np.zeros(3)
        if self.previous is not None:
            dt=timestamp-self.previous[0]
            if abs(dt-.05)>1e-6:raise ValueError('Expected unchanged20Hz clock')
            velocity=(target-self.previous[1])/dt;velocity[2]=0
            speed=float(np.linalg.norm(velocity));velocity*=min(1.,3/max(speed,1e-12))
        self.previous=(timestamp,target.copy())
        current=position.copy();current[2]=self.geometry.ground_z
        predicted=target+velocity*.05
        radial=current[:2]-target[:2];distance=float(np.linalg.norm(radial));radial/=max(distance,1e-12)
        # Feed forward the observed target displacement, plus distance feedback.
        desired=np.r_[velocity[:2]*.05+radial*(1.75-distance)*.25,0.]
        desired*=min(1.,.35/max(float(np.linalg.norm(desired[:2])),1e-12))
        base=math.atan2(radial[1],radial[0]);goals=[]
        for radius in (1.65,1.9,2.25):
            for angle in (0.,-.4,.4,-.8,.8,-1.3,1.3,math.pi):
                goals.append(np.array([predicted[0]+radius*math.cos(base+angle),predicted[1]+radius*math.sin(base+angle),current[2]]))
        # All route candidates move along genuine native paths. The direct
        # feedback candidate is retained only if its actual chord is valid.
        motions=[(np.zeros(3),None,0.),(desired,None,0.)]
        for goal in goals:
            projected=self.geometry._project(goal)
            if projected is None or np.linalg.norm(projected[:2]-goal[:2])>.05:continue
            route=self.route(current,projected)
            if route is None:continue
            route=[np.asarray(p,dtype=float) for p in route]
            remaining=sum(float(np.linalg.norm(b[:2]-a[:2])) for a,b in zip(route,route[1:]))
            polyline=[current]+route
            # Native paths may start with millimetre projection/support points.
            # Consume arc length across these points instead of commanding one
            # tiny first waypoint on every observation. Actual chords are still
            # independently checked below; no corner may bypass NavMesh checks.
            for step in (.0625,.125,.20,.275,.35):
                left=step;endpoint=current.copy()
                for point in polyline[1:]:
                    chord=point-endpoint;chord[2]=0.;length=float(np.linalg.norm(chord[:2]))
                    if length<1e-9:continue
                    if length>=left:
                        endpoint=endpoint+chord*(left/length);left=0.;break
                    endpoint=endpoint+chord;left-=length
                motions.append((endpoint-current,projected,remaining))
        candidates=[];seen=set();rejected=dict(native=0,collision=0)
        for delta,goal,remaining in motions:
            fx=math.cos(yaw)*delta[0]+math.sin(yaw)*delta[1];fy=-math.sin(yaw)*delta[0]+math.cos(yaw)*delta[1]
            scale=max(1.,abs(fx)/.375,abs(fy)/.25);fx/=scale;fy/=scale
            actual=np.array([math.cos(yaw)*fx-math.sin(yaw)*fy,math.sin(yaw)*fx+math.cos(yaw)*fy,0.])
            end=current+actual;key=tuple(np.round(end[:2],5))
            if key in seen:continue
            seen.add(key)
            if not self.geometry.path_is_valid(current,current+actual/2) or not self.geometry.path_is_valid(current+actual/2,end):rejected['native']+=1;continue
            # Short-step swept separation under the same observed-velocity
            # prediction; this is a search margin, not a changed score rule.
            r0=current[:2]-target[:2];dr=actual[:2]-velocity[:2]*.05
            alpha=float(np.clip(-r0@dr/max(float(dr@dr),1e-20),0,1))
            if np.linalg.norm(r0+alpha*dr)<.65:rejected['collision']+=1;continue
            desired_yaw=math.atan2(predicted[1]-end[1],predicted[0]-end[0]);turn=float(np.clip(wrap(desired_yaw-yaw),-.157,.157));next_yaw=yaw+turn
            local_eye=eye-position;co,si=math.cos(turn),math.sin(turn)
            candidate_eye=end+np.array([co*local_eye[0]-si*local_eye[1],si*local_eye[0]+co*local_eye[1],eye[2]-current[2]])
            clear=self._clear(candidate_eye,predicted,next_yaw)
            root_distance=float(np.linalg.norm(end[:2]-predicted[:2]));bearing=abs(wrap(desired_yaw-next_yaw))
            eligible=clear>=5 and 1.05<=root_distance<=2.95 and bearing<=math.pi/6
            # Every candidate is compared to the SAME desired displacement and
            # target-distance error. A hold has no special zero-goal bonus.
            motion_error=float(np.linalg.norm(actual[:2]-desired[:2]))
            score=-5*abs(root_distance-1.75)-4*motion_error-2*bearing+.04*clear
            progress=0. if goal is None else float(np.linalg.norm(actual[:2]))
            recovery_score=-remaining+progress if goal is not None else -1e6
            candidates.append(dict(score=score,clear_rays=clear,distance_m=root_distance,bearing_rad=bearing,goal=None if goal is None else goal.tolist(),actual_predicted_endpoint=end.tolist(),normalized_action=[fx/.375,fy/.25,turn/.157],eligible=bool(eligible),motion_error_m=motion_error,recovery_score=recovery_score))
        good=[c for c in candidates if c['eligible']]
        mode='visible_following' if good else 'native_route_recovery'
        # Loss is not a command to freeze. Prefer a native path step reducing
        # remaining route length, while still enforcing actual motion constraints.
        if good:selected=max(good,key=lambda c:c['score'])
        elif candidates:
            routes=[c for c in candidates if c['goal'] is not None]
            selected=max(routes,key=lambda c:(c['recovery_score'],c['clear_rays'],-c['bearing_rad'])) if routes else max(candidates,key=lambda c:c['score'])
        else:selected=None
        if selected is None:action=[0.,0.,float(np.clip(wrap(math.atan2(target[1]-current[1],target[0]-current[0])-yaw)/.157,-1,1))];mode='no_native_motion_available'
        else:action=selected['normalized_action']
        if not all(math.isfinite(v) and abs(v)<=1+1e-12 for v in action):raise ValueError('Illegal normalized action')
        return list(map(float,action)),dict(controller=VERSION,forecast='past_observed_constant_velocity_50ms',timestamp=timestamp,target=target.tolist(),position=position.tolist(),yaw=float(yaw),velocity_estimate=velocity.tolist(),desired_displacement_m=desired.tolist(),mode=mode,selected=selected,feasible_candidates=len(candidates),eligible_candidates=len(good),rejected_candidates=rejected,normalized_action=action)
