"""Explicit session-layer canonical root publication; no simulation API calls.

USD/Gf use row vectors: world = local @ effective_parent. One least-local
correction is inserted after the last reset token, preserving every original
token and op value. Original ops are recomposed without the old correction on
each call. Unsupported singular/reflected/sheared world transforms fail.

The correction is a single default-valued current-state publication, with no
authored time samples. It does not support historical USD replay; actual prior
matrices remain in the controller's raw event log.
"""
import copy
import math
import numpy as np

OP_NAME = 'xformOp:transform:sageCanonicalRoot'
OP_SUFFIX = 'sageCanonicalRoot'
NUMERIC_TOLERANCE = 1e-9
TIME_POLICY = 'single_default_current_state_no_usd_history_replay'


def _matrix(value):
    matrix = np.array([[float(value[i][j]) for j in range(4)] for i in range(4)], dtype=float, copy=True)
    if not np.isfinite(matrix).all() or not np.allclose(matrix[:,3],[0,0,0,1],atol=1e-10,rtol=0):
        raise ValueError('Unknown/nonaffine actual transform matrix')
    return matrix


def _inverse(matrix):
    inverse = np.linalg.inv(matrix)
    if not np.isfinite(inverse).all() or not np.allclose(matrix@inverse,np.eye(4),atol=NUMERIC_TOLERANCE,rtol=0):
        raise ValueError('Actual transform is singular or cannot be inverted reliably')
    return inverse


def _rotation(quaternion):
    if (not isinstance(quaternion,(list,tuple)) or len(quaternion)!=4
            or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in quaternion)):
        raise ValueError('Canonical quaternion must be finite xyzw')
    q=np.asarray(quaternion,dtype=float);norm=float(np.linalg.norm(q))
    if abs(norm-1)>1e-3:raise ValueError('Canonical quaternion is not unit length')
    x,y,z,w=q/norm
    # Transpose of the familiar column-vector rotation.
    return np.array([[1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)],
                     [2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],
                     [2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)]],dtype=float)


def split_world_matrix(matrix):
    """Return positive non-sheared stretch and proper row-vector rotation."""
    matrix=_matrix(matrix);_inverse(matrix)
    linear=matrix[:3,:3]
    if np.linalg.det(linear)<=0:raise ValueError('Reflected or singular world transform is unsupported')
    u,s,vt=np.linalg.svd(linear)
    rotation=u@vt;stretch=linear@rotation.T
    limit=1e-9+1e-8*float(np.max(np.abs(np.diag(stretch))))
    if np.max(np.abs(stretch-np.diag(np.diag(stretch))))>limit:
        raise ValueError('Sheared/off-diagonal world stretch is unsupported')
    if (not np.allclose(stretch@rotation,linear,atol=NUMERIC_TOLERANCE,rtol=1e-10)
            or not np.allclose(rotation@rotation.T,np.eye(3),atol=NUMERIC_TOLERANCE,rtol=0)):
        raise ValueError('Actual world scale/rotation factorization is unsupported')
    return stretch,rotation


def correction_matrix(base_local,parent_world,reset,position_world,quaternion_xyzw):
    if type(reset) is not bool:raise ValueError('Actual resetXformStack must be known bool')
    base=_matrix(base_local);parent=_matrix(parent_world);effective=np.eye(4) if reset else parent
    original_world=base@effective
    stretch,rotation=split_world_matrix(original_world)
    if (not isinstance(position_world,(list,tuple)) or len(position_world)!=3
            or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in position_world)):
        raise ValueError('Canonical world position must be finite xyz')
    target=np.eye(4);target[:3,:3]=stretch@_rotation(quaternion_xyzw);target[3,:3]=position_world
    correction=_inverse(base)@target@_inverse(effective)
    if not np.allclose(base@correction@effective,target,atol=NUMERIC_TOLERANCE,rtol=1e-10):
        raise ValueError('Canonical correction does not recompose to the target world matrix')
    return correction,dict(base_local=base.tolist(),parent_world=parent.tolist(),
        effective_parent_world=effective.tolist(),reset_xform_stack=reset,
        original_world=original_world.tolist(),preserved_stretch_world=stretch.tolist(),
        original_rigid_rotation_world=rotation.tolist(),target_world=target.tolist(),
        correction_matrix=correction.tolist())


def _value(value):
    if value is None or isinstance(value,(str,bool,int,float)):return value
    if hasattr(value,'GetReal') and hasattr(value,'GetImaginary'):
        return dict(real=float(value.GetReal()),imaginary=[float(v) for v in value.GetImaginary()])
    try:return [_value(v) for v in value]
    except TypeError:return repr(value)


def _original_attributes(prim,tokens,time):
    records={}
    for token in tokens:
        if token=='!resetXformStack!':continue
        name=token[len('!invert!'):] if token.startswith('!invert!') else token
        if name==OP_NAME:continue
        attr=prim.GetAttribute(name)
        if not attr or not attr.IsValid():raise ValueError('Original xformOp token has no valid attribute: '+name)
        records[name]=dict(type=str(attr.GetTypeName()),value_at_time=_value(attr.Get(time)),
            default_value=_value(attr.Get()),time_samples=list(attr.GetTimeSamples()))
    return records


def _write_readback(stage,prim_path,timecode):
    """Best-effort actual public USD reads, retained even when a guard fails."""
    from pxr import Usd,UsdGeom
    record={'errors':{}}
    def read(name,callback):
        try:record[name]=callback()
        except Exception as error:record['errors'][name]=type(error).__name__+': '+str(error)
    time=Usd.TimeCode(float(timecode));prim=stage.GetPrimAtPath(prim_path)
    xf=UsdGeom.Xformable(prim);attr=prim.GetAttribute(OP_NAME)
    read('time_domains',lambda:dict(stage_time_codes_per_second=float(stage.GetTimeCodesPerSecond()),
        stage_frames_per_second=float(stage.GetFramesPerSecond()),
        root_layer=dict(identifier=stage.GetRootLayer().identifier,
            time_codes_per_second=float(stage.GetRootLayer().timeCodesPerSecond),
            frames_per_second=float(stage.GetRootLayer().framesPerSecond),
            has_authored_time_codes_per_second=bool(stage.GetRootLayer().HasTimeCodesPerSecond())),
        session_layer=dict(identifier=stage.GetSessionLayer().identifier,
            time_codes_per_second=float(stage.GetSessionLayer().timeCodesPerSecond),
            frames_per_second=float(stage.GetSessionLayer().framesPerSecond),
            has_authored_time_codes_per_second=bool(stage.GetSessionLayer().HasTimeCodesPerSecond()))))
    def session_mapping():
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            offset=stage.GetEditTarget().GetMapFunction().timeOffset
            layer_only=dict(offset=float(offset.offset),scale=float(offset.scale),description=str(offset))
        offset=stage.GetEditTargetForLocalLayer(stage.GetSessionLayer()).GetMapFunction().timeOffset
        return dict(layer_only=layer_only,stage_local_layer=dict(offset=float(offset.offset),
            scale=float(offset.scale),description=str(offset)))
    read('session_edit_target_time_offset',session_mapping)
    def own_attribute():
        times=list(attr.GetTimeSamples())
        stack=[]
        for spec in attr.GetPropertyStack(time):
            layer=spec.layer;path=spec.path
            samples=list(layer.ListTimeSamplesForPath(path))
            stack.append(dict(layer_identifier=layer.identifier,path=str(path),
                default_value=_value(spec.default),time_samples=samples,
                sample_values=[dict(time=float(t),value=_value(layer.QueryTimeSample(path,t))) for t in samples]))
        session=stage.GetSessionLayer();path=attr.GetPath();spec=session.GetAttributeAtPath(path)
        samples=list(session.ListTimeSamplesForPath(path))
        return dict(value_at_time=_value(attr.Get(time)),default_value=_value(attr.Get()),
            time_samples=times,sample_values=[dict(time=float(t),value=_value(attr.Get(Usd.TimeCode(t)))) for t in times],
            resolve_source=str(attr.GetResolveInfo(time).GetSource()),property_stack=stack,
            session_property=dict(path=str(path),exists=spec is not None,
                default_value=None if spec is None else _value(spec.default),time_samples=samples,
                sample_values=[dict(time=float(t),value=_value(session.QueryTimeSample(path,t))) for t in samples]))
    read('own_attribute',own_attribute)
    read('own_op_transform',lambda:_matrix(UsdGeom.XformOp(attr).GetOpTransform(time)).tolist())
    read('op_order',lambda:[str(v) for v in xf.GetXformOpOrderAttr().Get()])
    read('reset_xform_stack',lambda:bool(xf.GetResetXformStack()))
    def composition():
        base=np.eye(4);composed=np.eye(4);ops=[]
        for op in xf.GetOrderedXformOps():
            matrix=_matrix(op.GetOpTransform(time));name=str(op.GetOpName())
            ops.append(dict(name=name,matrix=matrix.tolist()))
            composed=matrix@composed
            if str(op.GetAttr().GetName())!=OP_NAME:base=matrix@base
        return dict(ordered_op_transforms=ops,base_local=base.tolist(),local_from_ops=composed.tolist())
    read('composition',composition)
    read('local',lambda:_matrix(xf.GetLocalTransformation(time)).tolist())
    read('parent_world',lambda:_matrix(UsdGeom.XformCache(time).GetParentToWorldTransform(prim)).tolist())
    read('world',lambda:_matrix(UsdGeom.XformCache(time).GetLocalToWorldTransform(prim)).tolist())
    return record


def read_world_pose(stage,prim_path,timecode):
    from pxr import Usd,UsdGeom,Gf
    time=Usd.TimeCode(float(timecode));prim=stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Xformable):raise ValueError('Actual SkelRoot Xformable unavailable')
    # A fresh cache is mandatory: XformCache does not invalidate on stage edits.
    matrix=_matrix(UsdGeom.XformCache(time).GetLocalToWorldTransform(prim))
    stretch,rotation=split_world_matrix(matrix)
    rigid_values=np.eye(4);rigid_values[:3,:3]=rotation
    rigid=Gf.Matrix4d(*rigid_values.reshape(-1).tolist())
    q=rigid.ExtractRotationQuat();imag=q.GetImaginary()
    return dict(position_world=matrix[3,:3].tolist(),
        quaternion_xyzw=[float(imag[i]) for i in range(3)]+[float(q.GetReal())],
        matrix_world=matrix.tolist(),stretch_world=stretch.tolist(),timeline_timecode=float(timecode),
        boundary='Actual fresh USD world matrix; rotation extracted only after preserving/separating actual supported stretch; no renderer certificate')


class PublicationError(RuntimeError):
    def __init__(self,message,evidence):
        super().__init__(message);self.evidence=copy.deepcopy(evidence)


class UsdRootPublisher:
    def __init__(self,stage):
        self.stage=stage;self._original_orders={}

    def publish(self,prim_path,position_world,quaternion_xyzw,timecode):
        from pxr import Usd,UsdGeom,Gf,Vt
        evidence=dict(status='failed',prim_path=str(prim_path),timecode=float(timecode),
            correction_time_policy=TIME_POLICY,write_readback=None,
            op_name=OP_NAME,edit_layer=None,original_op_order=None,original_attributes=None,
            base_local=None,parent_world=None,actual_world_before=None,actual_world_after=None,
            write_attempted=False,write_returned=False,error=None)
        try:
            stage=self.stage;time=Usd.TimeCode(float(timecode));prim=stage.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid() or prim.IsInstanceProxy() or not prim.IsA(UsdGeom.Xformable):
                raise ValueError('Actual writable non-proxy SkelRoot Xformable unavailable')
            xf=UsdGeom.Xformable(prim);tokens=[str(v) for v in (xf.GetXformOpOrderAttr().Get() or [])]
            reset=xf.GetResetXformStack();evidence['reset_xform_stack']=reset
            first=prim_path not in self._original_orders
            if first:
                if OP_NAME in tokens or prim.HasAttribute(OP_NAME):raise ValueError('Unknown preexisting canonical correction op')
                original=tokens[:]
            else:
                original=self._original_orders[prim_path]
                expected=self._with_correction(original)
                if tokens!=expected:raise ValueError('Original/canonical xformOpOrder changed unexpectedly')
            evidence['original_op_order']=original[:]
            evidence['op_order_before']=tokens[:]
            evidence['original_attributes']=_original_attributes(prim,original,time)
            local=_matrix(xf.GetLocalTransformation(time))
            parent=_matrix(UsdGeom.XformCache(time).GetParentToWorldTransform(prim))
            world=_matrix(UsdGeom.XformCache(time).GetLocalToWorldTransform(prim))
            evidence.update(local_with_existing_correction=local.tolist(),parent_world=parent.tolist(),
                            actual_world_before=world.tolist())
            base=np.eye(4);own=np.eye(4)
            for op in xf.GetOrderedXformOps():
                matrix=_matrix(op.GetOpTransform(time))
                if str(op.GetAttr().GetName())==OP_NAME:own=matrix
                else:base=matrix@base
            evidence['base_local']=base.tolist()
            if not np.allclose(base@own,local,atol=NUMERIC_TOLERANCE,rtol=1e-10):
                raise ValueError('Actual USD op composition differs from supported B@C convention')
            effective=np.eye(4) if reset else parent
            if not np.allclose(local@effective,world,atol=NUMERIC_TOLERANCE,rtol=1e-10):
                raise ValueError('Actual parent/reset world composition differs')
            correction,computed=correction_matrix(base,parent,reset,position_world,quaternion_xyzw)
            evidence.update(computed)
            layer=stage.GetSessionLayer();evidence['edit_layer']=layer.identifier
            order=self._with_correction(original)
            with Usd.EditContext(stage,layer):
                if first:
                    op=xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble,OP_SUFFIX)
                    xf.GetXformOpOrderAttr().Set(Vt.TokenArray(order))
                else:op=UsdGeom.XformOp(prim.GetAttribute(OP_NAME))
                if op.GetAttr().GetTimeSamples():
                    raise ValueError('Current-state correction unexpectedly contains time samples')
                evidence['write_attempted']=True
                returned=op.Set(Gf.Matrix4d(*correction.reshape(-1).tolist()),Usd.TimeCode.Default())
                if returned is not True:raise ValueError('Canonical USD op setter did not report success')
                evidence['write_returned']=True
            self._original_orders[prim_path]=original[:]
            evidence['write_readback']=_write_readback(stage,prim_path,timecode)
            readback=evidence['write_readback']
            if readback['errors']:raise ValueError('Actual post-write USD evidence is incomplete')
            own=readback['own_attribute']
            if (own['time_samples'] or own['session_property']['time_samples']
                    or any(s['time_samples'] for s in own['property_stack'])):
                raise ValueError('Current-state correction authored unexpected time samples')
            for value in (own['value_at_time'],own['default_value'],own['session_property']['default_value'],readback['own_op_transform']):
                if value is None or not np.allclose(value,correction,atol=NUMERIC_TOLERANCE,rtol=1e-10):
                    raise ValueError('Actual current/default/session/op correction differs from the requested matrix')
            evidence['op_order_after']=[str(v) for v in xf.GetXformOpOrderAttr().Get()]
            evidence['original_attributes_after']=_original_attributes(prim,original,time)
            if (evidence['op_order_after']!=order or evidence['original_attributes_after']!=evidence['original_attributes']
                    or xf.GetResetXformStack()!=reset):
                raise ValueError('Canonical USD publication changed an original op/order/reset')
            after=read_world_pose(stage,prim_path,timecode)
            evidence['actual_world_after']=after['matrix_world'];evidence['actual_pose_after']=after
            if not np.allclose(after['matrix_world'],computed['target_world'],atol=NUMERIC_TOLERANCE,rtol=1e-10):
                raise ValueError('Fresh actual USD world matrix did not match the computed target')
            evidence.update(status='actual_usd_matrix_publication_verified',
                original_ops_unchanged=True,reset_unchanged=True,absolute_correction_not_accumulated=True)
            return evidence
        except Exception as error:
            evidence['error']=type(error).__name__+': '+str(error)
            if evidence['write_readback'] is None:
                try:evidence['write_readback']=_write_readback(self.stage,prim_path,timecode)
                except Exception as read_error:evidence['write_readback']={'errors':{'readback':type(read_error).__name__+': '+str(read_error)}}
            raise PublicationError(evidence['error'],evidence) from error

    @staticmethod
    def _with_correction(original):
        index=max((i+1 for i,token in enumerate(original) if token=='!resetXformStack!'),default=0)
        return original[:index]+[OP_NAME]+original[index:]
