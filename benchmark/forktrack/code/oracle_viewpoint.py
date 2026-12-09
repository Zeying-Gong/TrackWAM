"""Visible-observation-only viewpoint routing. No simulator access or future GT."""
import math
import numpy as np
CONFIG=dict(version=2,policy='visible_forecast_camera_viewpoint_routes',camera_model='actual_usd_camera_axes_apertures_bounded_yaw',maximum_forecast_yaw_rate=2.,minimum_follow_distance_m=1.8,maximum_follow_distance_m=3.,frustum_margin_fraction=.92,horizons_seconds=[.025,.25,.5,1.,1.5],forecast_seconds=.8,goal_radius_m=2.2,goal_angles=8,lookahead_m=.6,forecast_speed_mps=1.5,minimum_gain=.04,replan_seconds=.2,endpoint_tolerance_m=.05,loss='no_queries_no_translation',forecast='last_visible_observed_constant_velocity',ray_offsets_m=[[-.15,0,1.1],[.15,0,1.1],[0,-.15,1.1],[0,.15,1.1],[0,0,1.65],[0,0,.75],[0,0,.35]])
def vec(x,n):
 a=np.asarray(x,dtype=float)
 if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('Invalid viewpoint vector')
 return a

def along(route,distance):
 for a,b in zip(route,route[1:]):
  length=float(np.linalg.norm(b[:2]-a[:2]))
  if length>1e-9 and distance<=length:return a+(b-a)*distance/length
  distance-=length
 return route[-1].copy()

def choose(*,position,eye,target,velocity,preferred,forward,left,forward_limit,lateral_limit,too_close,visible,goals=None,camera=None,path,plan,ray,safe):
 record=dict(configuration=CONFIG,inputs=dict(position=np.asarray(position,dtype=float).tolist(),eye=np.asarray(eye,dtype=float).tolist(),target=np.asarray(target,dtype=float).tolist(),velocity=np.asarray(velocity,dtype=float).tolist(),preferred=np.asarray(preferred,dtype=float).tolist(),forward=np.asarray(forward,dtype=float).tolist(),left=np.asarray(left,dtype=float).tolist(),forward_limit=forward_limit,lateral_limit=lateral_limit,too_close=too_close,visible=visible,goals=goals,camera=camera),calls=[],candidates=[],selected='preferred',selected_goal=None)
 original=vec(preferred,2)
 if not visible:
  record['state']='visual_loss';record['output']=np.zeros(2).tolist();return np.zeros(2),record
 p,e,t,v,f,l=vec(position,3),vec(eye,3),vec(target,3),vec(velocity,3),vec(forward,2),vec(left,2)
 if max(float(np.linalg.norm(v[:2])),0)>3:v=v*3/float(np.linalg.norm(v[:2]))
 if not all(math.isfinite(x) and x>0 for x in [forward_limit,lateral_limit]):raise ValueError('Invalid body limits')
 def call(kind,*args):
  q=dict(kind=kind,args=[np.asarray(a).tolist() for a in args],result=None);record['calls'].append(q)
  value={'path':path,'plan':plan,'ray':ray,'safe':safe}[kind](*args)
  if kind!='plan' and type(value) not in (bool,np.bool_):raise ValueError('Unknown viewpoint geometry/safety')
  if kind=='plan':q['result']=None if value is None else [vec(x,3).tolist() for x in value]
  else:q['result']=bool(value)
  return q['result']
 def cap(u):
  return u*min(1.,forward_limit/max(abs(float(u@f)),1e-12),lateral_limit/max(abs(float(u@l)),1e-12))
 initial_distance=float(np.linalg.norm(t[:2]-p[:2]))
 toward=(t[:2]-p[:2])/max(initial_distance,1e-12)
 if camera is None:camera=dict(look=[*f,0.],right=[f[1],-f[0],0.],up=[0.,0.,1.],hfov_rad=math.radians(67.75),vfov_rad=math.radians(53.))
 look,right,up=(vec(camera[k],3) for k in ('look','right','up'))
 if any(abs(float(np.linalg.norm(x))-1)>1e-5 for x in (look,right,up)) or any(abs(float(a@b))>1e-5 for a,b in [(look,right),(look,up),(right,up)]):raise ValueError('Camera basis is not orthonormal')
 hfov=float(camera['hfov_rad']);vfov=float(camera['vfov_rad'])
 if not (0<hfov<math.pi and 0<vfov<math.pi):raise ValueError('Invalid camera aperture')
 def rotate(x,a):return np.array([math.cos(a)*x[0]-math.sin(a)*x[1],math.sin(a)*x[0]+math.cos(a)*x[1],x[2]])
 def visibility(positions):
  samples=[];details=[]
  for h,x in zip(CONFIG['horizons_seconds'],positions):
   x=x.copy();x[2]=p[2];target_at=t+v*h
   target_yaw=math.atan2(target_at[1]-x[1],target_at[0]-x[0]);initial_yaw=math.atan2(look[1],look[0]);error=math.atan2(math.sin(target_yaw-initial_yaw),math.cos(target_yaw-initial_yaw))
   turn=max(-CONFIG['maximum_forecast_yaw_rate']*h,min(CONFIG['maximum_forecast_yaw_rate']*h,error))
   eye_at=x+rotate(e-p,turn);axes=[rotate(a,turn) for a in (look,right,up)]
   distance=float(np.linalg.norm(target_at[:2]-x[:2]));distance_ok=distance>=min(CONFIG['minimum_follow_distance_m'],initial_distance)-1e-6 and distance<=max(CONFIG['maximum_follow_distance_m'],initial_distance)+1e-6
   clear=0
   for off in CONFIG['ray_offsets_m']:
    point=target_at+np.array(off);delta=point-eye_at;depth=float(delta@axes[0]);horizontal=float(delta@axes[1]);vertical=float(delta@axes[2])
    in_frame=depth>0 and abs(horizontal)<=depth*math.tan(hfov/2)*CONFIG['frustum_margin_fraction'] and abs(vertical)<=depth*math.tan(vfov/2)*CONFIG['frustum_margin_fraction']
    unblocked=not call('ray',eye_at,point)
    clear+=bool(in_frame and unblocked and distance_ok)
   samples.append(clear/len(CONFIG['ray_offsets_m']));details.append(dict(seconds=h,distance_m=distance,distance_valid=distance_ok,yaw_change_rad=turn))
  return samples,.65*min(samples[1:])+.35*float(np.mean(samples[1:])),details
 # Forecast the original motion only through verified ground; after the first
 # blocked segment, hold the last verified point for the remaining horizon.
 last=p.copy();positions=[];halt=False
 for h in CONFIG['horizons_seconds']:
  nxt=p+np.r_[original*h,0.]
  if not halt and call('path',last,nxt):last=nxt
  else:halt=True
  positions.append(last.copy())
 samples,base,details=visibility(positions);record['candidates'].append(dict(id='preferred',samples=samples,score=base,forecast_halted=halt,camera_forecast=details));best=(base,None,original,'preferred')
 if base>=1.-1e-12:
  record.update(state='full_horizon_clear',output=original.tolist());return original,record
 if goals is None:
  center=t+v*CONFIG['forecast_seconds'];goals=[(center+np.array([CONFIG['goal_radius_m']*math.cos(i*2*math.pi/CONFIG['goal_angles']),CONFIG['goal_radius_m']*math.sin(i*2*math.pi/CONFIG['goal_angles']),0.])).tolist() for i in range(CONFIG['goal_angles'])]
 for i,g in enumerate(goals):
  goal=vec(g,3);item=dict(id='view_'+str(i),goal=goal.tolist(),accepted=False);record['candidates'].append(item)
  if np.linalg.norm(goal[:2]-t[:2])<1.2:item['reason']='target_too_near';continue
  raw=call('plan',p,goal)
  if raw is None or len(raw)<2:item['reason']='no_route';continue
  pts=[vec(x,3) for x in raw]
  if np.linalg.norm(pts[0][:2]-p[:2])>.05 or np.linalg.norm(pts[-1][:2]-goal[:2])>.05:item['reason']='endpoint_mismatch';continue
  route=[p,*pts,goal]
  if not all(call('path',a,b) for a,b in zip(route,route[1:])):item['reason']='route_invalid';continue
  length=sum(float(np.linalg.norm(b[:2]-a[:2])) for a,b in zip(route,route[1:]));item['route_length']=length
  if length<.05:item['reason']='already_at_goal';continue
  waypoint=along(route,min(length,CONFIG['lookahead_m']));waypoint[2]=p[2]
  if not call('path',p,waypoint):
   waypoint=next((x.copy() for x in route[1:] if np.linalg.norm(x[:2]-p[:2])>1e-4 and call('path',p,x)),None)
  if waypoint is None:item['reason']='no_local_connector';continue
  delta=waypoint[:2]-p[:2];u=cap(delta/max(float(np.linalg.norm(delta)),1e-12)*min(1.5,length/.5))
  if too_close and float(u@toward)>min(0.,float(original@toward))+1e-6:item['reason']='retreat_direction';continue
  if not call('safe',u) or not call('path',p,p+np.r_[u*.025,0.]):item['reason']='unsafe_first_action';continue
  positions=[along(route,min(length,min(CONFIG['forecast_speed_mps'],float(np.linalg.norm(u)))*h)) for h in CONFIG['horizons_seconds']]
  fractions,score,details=visibility(positions);item.update(accepted=True,samples=fractions,score=score,camera_forecast=details,waypoint=waypoint.tolist(),velocity=u.tolist())
  if any(not d['distance_valid'] for d in details):item.update(accepted=False,reason='forecast_tracking_distance');continue
  if score>best[0]+1e-12:best=(score,goal,u,item['id'])
 if best[1] is not None and best[0]>=base+CONFIG['minimum_gain']:
  record.update(selected=best[3],selected_goal=best[1].tolist(),output=best[2].tolist(),state='viewpoint_route_selected')
 else:record.update(output=original.tolist(),state='no_better_verified_viewpoint')
 return np.array(record['output']),record

def replay(record):
 index=0
 def callback(kind):
  def f(*args):
   nonlocal index
   q=record['calls'][index];index+=1
   if q['kind']!=kind or len(args)!=len(q['args']) or any(not np.allclose(a,b,atol=1e-10,rtol=0) for a,b in zip(args,q['args'])):raise ValueError('Viewpoint replay query mismatch')
   return q['result']
  return f
 output,actual=choose(**record['inputs'],**{k:callback(k) for k in ['path','plan','ray','safe']})
 if index!=len(record['calls']) or actual!=record:raise ValueError('Viewpoint decision replay mismatch')
 return True


def audit_rows(rows,manifest):
    if manifest.get('oracle_viewpoint_control')!=CONFIG:raise ValueError('Unknown viewpoint configuration')
    from tracking_review_audit import _audit_strict_path_record
    count=selected=0
    for row in rows[:-1]:
        for tick in row.get('oracle_visual_substeps',[]):
            oc=tick.get('occlusion_avoidance') or {};record=oc.get('viewpoint_planning')
            if record is None:
                if tick.get('allow_navigation') and oc.get('state') not in (None,'known_blocked_hold'):
                    # Visible-route stationary holds bypass the selector entirely.
                    if (tick.get('visible_detour') or {}).get('mode') not in ('known_unavailable_hold','verified_route_standoff_hold'):raise ValueError('Missing viewpoint decision')
                continue
            if not tick['allow_navigation']:raise ValueError('Viewpoint queried hidden target')
            decision=record['decision'];replay(decision);count+=1;selected+=decision['selected']!='preferred'
            inputs=decision['inputs']
            cam=inputs['camera'];matrix=np.asarray(record['actual_camera_matrix'],dtype=float);pars=record['actual_camera_parameters']
            if matrix.shape!=(4,4) or not np.isfinite(matrix).all():raise ValueError('Invalid actual camera matrix')
            for key,index,sign in [('look',2,-1.),('right',0,1.),('up',1,1.)]:
                axis=sign*matrix[index,:3];axis=axis/np.linalg.norm(axis)
                if not np.allclose(cam[key],axis,atol=1e-10,rtol=0):raise ValueError('Camera forecast basis differs from actual matrix')
            for field,aperture in [('hfov_rad','horizontal_aperture'),('vfov_rad','vertical_aperture')]:
                if abs(cam[field]-2*math.atan(pars[aperture]/(2*pars['focal_length'])))>1e-12:raise ValueError('Camera forecast FOV differs from actual aperture')

            for key,expected in [('position',oc['current_position_world']),('eye',oc['camera_eye_world']),('target',oc['observed_target_position_world']),('velocity',oc['target_velocity_used_mps'])]:
                if not np.allclose(inputs[key],expected,rtol=0,atol=2e-6):raise ValueError('Viewpoint observation binding differs')
            if not np.allclose(decision['output'],oc['preferred_velocity_world_mps'],rtol=0,atol=2e-6):raise ValueError('Viewpoint output not applied to native selector')
            paths=[q for q in decision['calls'] if q['kind']=='path']
            if len(paths)!=len(record['geometry']):raise ValueError('Missing viewpoint geometry evidence')
            for q,g in zip(paths,record['geometry']):
                valid,_=_audit_strict_path_record(g,*q['args'],oc['navmesh_geometry'],'viewpoint')
                if valid!=q['result']:raise ValueError('Viewpoint strict geometry mismatch')
            plans=[q for q in decision['calls'] if q['kind']=='plan']
            if len(plans)!=len(record['native_routes']):raise ValueError('Missing viewpoint native route')
            for q,g in zip(plans,record['native_routes']):
                if q['args']!=[g['start'],g['end']] or q['result']!=g['points']:raise ValueError('Viewpoint native route mismatch')
            safety=[q for q in decision['calls'] if q['kind']=='safe']
            if len(safety)!=len(record['safety']):raise ValueError('Missing viewpoint NPC record')
            for q,g in zip(safety,record['safety']):
                if q['args']!=[g['velocity']] or q['result']!=g['safe'] or g['safe']!=(g['margin']>=0 and not g['closing']):raise ValueError('Viewpoint NPC eligibility differs')
    return dict(passed=True,visible_decisions=count,selected_decisions=selected,scope='Recorded proposal replay and source-bound strict NavMesh checks; original downstream actual NPC and movement audits remain required')
