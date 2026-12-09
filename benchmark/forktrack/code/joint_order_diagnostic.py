"""Read native named joints and compare USD-order forward kinematics.

No result is used by a controller or admission gate. No state is applied.
Pose agreement at sampled times is not a validated animation replay.
"""
import json,math

def read(behavior,pose_io,timeline,bone_state):
    try:
        import carb,omni.usd
        from pxr import Usd,UsdGeom,UsdSkel,Gf
        stage=omni.usd.get_context().get_stage()
        prim=stage.GetPrimAtPath(str(behavior.prim_path))
        skeletons=[p for p in Usd.PrimRange(prim) if p.IsA(UsdSkel.Skeleton)]
        result=dict(status='reading',read_only_diagnostic=True,pose_applied=False,
                    character_path=str(behavior.prim_path),
                    skeleton_paths=[str(p.GetPath()) for p in skeletons],
                    sampled_pose_only=True,animated_pose_mapping_not_validated=True,
                    actual_pose_replay_validated=False)
        if len(skeletons)!=1:
            result.update(status='ambiguous_skeleton_count');return result
        skel=UsdSkel.Skeleton(skeletons[0]);joints=list(map(str,skel.GetJointsAttr().Get()))
        count=bone_state['joint_count'];assert len(joints)==count
        names=[name.rsplit('/',1)[-1] for name in joints]
        if len(set(names))!=count:
            result.update(status='duplicate_leaf_names_no_unique_native_lookup',usd_joints=joints);return result
        topology=UsdSkel.Topology(joints);parents=list(map(int,topology.GetParentIndices()))
        assert len(parents)==count
        timecode=Usd.TimeCode(float(timeline.get_current_time())*float(stage.GetTimeCodesPerSecond()))
        skel_world=UsdGeom.XformCache(timecode).GetLocalToWorldTransform(skeletons[0])
        character=pose_io._character(behavior)
        root_p=carb.Float3(0.,0.,0.);root_q=carb.Float4(0.,0.,0.,1.)
        character.get_world_transform(root_p,root_q)
        native_root=dict(position=[float(v) for v in root_p],quaternion_xyzw=[float(v) for v in root_q])
        native=[]
        for name in names:
            p=carb.Float3(0.,0.,0.);q=carb.Float4(0.,0.,0.,1.)
            okay=character.get_joint_transform(name,p,q)
            native.append(dict(name=name,available=bool(okay),position=[float(v) for v in p],quaternion_xyzw=[float(v) for v in q]))
        result.update(usd_joints=joints,parent_indices=parents,
                      native_named_world_joints=native,native_root=native_root,
                      stage_meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
                      skeleton_local_to_world=[[float(v) for v in row] for row in skel_world],
                      native_local_units_unassumed=True)
        if not all(row['available'] for row in native):
            result.update(status='native_named_joint_readback_incomplete');json.dumps(result,allow_nan=False);return result
        rest=skel.GetRestTransformsAttr().Get();assert len(rest)==count
        _,_,scales=UsdSkel.DecomposeTransforms(rest)
        root_matrix=UsdSkel.MakeTransform(Gf.Vec3f(*native_root['position']),
            Gf.Quatf(native_root['quaternion_xyzw'][3],Gf.Vec3f(*native_root['quaternion_xyzw'][:3])),Gf.Vec3h(1.,1.,1.))
        comparisons=[]
        for normalized in [False,True]:
            local=[]
            for p,q,scale in zip(bone_state['positions_native_local_units'],bone_state['rotations_xyzw'],scales):
                if normalized:
                    norm=math.hypot(*q);assert norm>0;q=[v/norm for v in q]
                local.append(UsdSkel.MakeTransform(Gf.Vec3f(*p),Gf.Quatf(q[3],Gf.Vec3f(*q[:3])),scale))
            concatenated=UsdSkel.ConcatJointTransforms(topology,local)
            for basis,matrix in [('usd_skeleton_world',skel_world),('native_character_world',root_matrix)]:
                errors=[]
                for index,named in enumerate(native):
                    xyz=(concatenated[index]*matrix).ExtractTranslation()
                    errors.append(math.dist([float(v) for v in xyz],named['position']))
                comparisons.append(dict(basis=basis,quaternions_normalized_for_diagnostic_math_only=normalized,
                    maximum_named_joint_position_error_stage_units=max(errors),
                    mean_named_joint_position_error_stage_units=sum(errors)/len(errors),
                    per_joint_position_errors_stage_units=errors,
                    all_positions_within_1e_5_stage_units=all(error<=1e-5 for error in errors)))
        result.update(status='sampled_named_joint_and_usd_order_comparison_complete',
                      rest_joint_scales=[[float(v) for v in s] for s in scales],comparisons=comparisons,
                      boundary='Keep all conventions, including failed comparisons. Sampled pose only; no joint reordering, normalization, or replay applied.')
        json.dumps(result,allow_nan=False)
        return result
    except Exception as error:
        partial=locals().get('result',{})
        partial.update(status='joint_order_diagnostic_unavailable',error=repr(error),
                       read_only_diagnostic=True,pose_applied=False,actual_pose_replay_validated=False)
        try:
            json.dumps(partial,allow_nan=False)
            return partial
        except Exception:
            return dict(status='joint_order_diagnostic_unavailable',error=repr(error),
                        partial_readback_not_serializable=True,pose_applied=False,
                        actual_pose_replay_validated=False)
