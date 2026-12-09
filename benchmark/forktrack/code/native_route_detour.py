"""Bounded native waypoint search, without moving authored endpoints or actors."""
import math
from native_route_preflight import validate_native_route

def _waypoint_detour(mesh, point_factory, geometry, start, goal, failed_query, original_length):
    origin=failed_query['end']
    records=[];valid=[]
    max_length=max(float(original_length)*1.5,float(original_length)+1.0)
    for radius in (.25,.5,1.0):
        for direction in range(8):
            angle=direction*math.pi/4
            waypoint=[origin[0]+radius*math.cos(angle),origin[1]+radius*math.sin(angle),origin[2]]
            item=dict(waypoint=waypoint,radius_m=radius,direction=direction,legs=[],status='checking')
            records.append(item)
            if geometry.path_is_valid(waypoint,waypoint) is not True:
                item.update(status='waypoint_invalid',diagnostic=geometry.last_path_diagnostic);continue
            combined=[];failed=False
            for a,b in [(start,point_factory(waypoint)),(point_factory(waypoint),goal)]:
                accepted=None;leg=dict(start=list(a),end=list(b),attempts=[]);item['legs'].append(leg)
                for straighten in (True,False):
                    attempt=dict(straighten=straighten);leg['attempts'].append(attempt)
                    result=mesh.query_shortest_path(a,b,agent_radius=.25,straighten=straighten)
                    points=[] if result is None else list(result.get_points())
                    xyz=[[float(v) for v in p] for p in points];attempt['points']=xyz
                    if len(xyz)<2:
                        attempt['status']='no_path';continue
                    if math.dist(xyz[0],a)>.05 or math.dist(xyz[-1],b)>.05:
                        attempt['status']='endpoint_invalid';continue
                    check=validate_native_route(xyz,geometry);attempt['preflight']=check
                    if check['passed']:
                        attempt['status']='valid';accepted=points;break
                    attempt['status']='geometry_invalid'
                if accepted is None:failed=True;break
                combined.extend(accepted)
            if failed:item['status']='leg_failed';continue
            check=validate_native_route(combined,geometry);item['joined_preflight']=check
            length=sum(math.dist(a,b) for a,b in zip(combined,combined[1:]));item['length_m']=length
            if not check['passed']:item['status']='join_failed';continue
            if length>max_length:item['status']='excessive_detour';continue
            item['status']='valid';valid.append((length,len(records)-1,combined))
    if not valid:return None,dict(passed=False,candidates=records,max_length_m=max_length)
    length,index,points=min(valid,key=lambda x:(x[0],x[1]))
    return points,dict(passed=True,candidates=records,selected_index=index,length_m=length,
        max_length_m=max_length,original_goals_unchanged=True,agent_radius_m=.25,endpoint_snap_m=.05)


def native_detour(mesh,point_factory,geometry,start,goal,failed_query,original_length):
    attempts=[]
    max_length=max(float(original_length)*1.5,float(original_length)+1.0)
    for straighten in (True,False):
        record=dict(direction='goal_to_start_then_reverse',straighten=straighten,agent_radius_m=.25)
        attempts.append(record)
        result=mesh.query_shortest_path(goal,start,agent_radius=.25,straighten=straighten)
        points=[] if result is None else list(reversed(list(result.get_points())))
        xyz=[[float(v) for v in p] for p in points];record['points']=xyz
        if len(xyz)<2:record['status']='no_path';continue
        if math.dist(xyz[0],start)>.05 or math.dist(xyz[-1],goal)>.05:
            record['status']='endpoint_invalid';continue
        check=validate_native_route(xyz,geometry);record['preflight']=check
        length=sum(math.dist(a,b) for a,b in zip(xyz,xyz[1:]));record['length_m']=length
        if not check['passed']:record['status']='geometry_invalid';continue
        if length>max_length:record['status']='excessive_detour';continue
        record['status']='valid'
        return points,dict(passed=True,selected_route='reversed_native_query_validated',reverse_attempts=attempts,
            max_length_m=max_length,original_goals_unchanged=True,agent_radius_m=.25,endpoint_snap_m=.05)
    points,evidence=_waypoint_detour(mesh,point_factory,geometry,start,goal,failed_query,original_length)
    evidence['reverse_attempts']=attempts
    return points,evidence
