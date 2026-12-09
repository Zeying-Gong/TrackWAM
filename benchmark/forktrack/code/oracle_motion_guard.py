"""Validate real native projection geometry before applying private oracle motion."""
import copy
import numpy as np


class OracleMotionGuardError(RuntimeError):
    def __init__(self,message,guard_diagnostic):
        super().__init__(message)
        self.guard_diagnostic=copy.deepcopy(guard_diagnostic)


def guard_native_projection(geometry,current,native,native_rejected,retreat_rejected,*,intentional_hold=False):
    """Return actual applied position/rejection and retained native query evidence.

    A false native segment can stop only at a separately verified valid current
    point. Unknown geometry and an already invalid current point always fail.
    """
    detail=dict(native_segment=None,applied_segment=None,applied_reused_native=False,calls=dict(path=0,query=0))
    diagnostic=dict(projection_navmesh_rejected=False,post_projection_navmesh=detail,
                    intentional_hold=bool(intentional_hold),intentional_hold_rejected_native_motion=False)
    try:
        current=np.asarray(current,dtype=float);native=np.asarray(native,dtype=float)
        if (current.shape!=(3,) or native.shape!=(3,) or not np.isfinite(current).all()
                or not np.isfinite(native).all()
                or not isinstance(native_rejected,(bool,np.bool_))
                or not isinstance(retreat_rejected,(bool,np.bool_))
                or type(intentional_hold) is not bool):
            raise ValueError('Invalid actual native projection inputs')

        def check(name,end):
            detail['calls']['path']+=1
            try:
                valid=geometry.path_is_valid(current,end)
            finally:
                record=geometry.last_path_diagnostic
                detail[name]=record
                detail['calls']['query']+=sum(query['native_query_calls'] for query in record['queries']) if isinstance(record,dict) else 0
            if not isinstance(valid,(bool,np.bool_)) or not isinstance(record,dict):
                raise ValueError('Actual motion geometry returned unknown evidence')
            return bool(valid),record

        native_valid,native_record=check('native_segment',native)
        diagnostic['projection_navmesh_rejected']=not native_valid
        queries=native_record.get('queries',[])
        if not queries or queries[0].get('kind')!='start' or queries[0].get('valid') is not True:
            raise ValueError('Actual current position is not strictly valid on NavMesh')
        hold_rejected=intentional_hold and not np.array_equal(native,current)
        diagnostic['intentional_hold_rejected_native_motion']=hold_rejected
        rejected=bool(native_rejected or retreat_rejected or not native_valid or hold_rejected)
        applied=current.copy() if rejected else native.copy()
        if rejected:
            applied_valid,_=check('applied_segment',applied)
            if not applied_valid:
                raise ValueError('Actual applied stop is not strictly valid on NavMesh')
        else:
            detail['applied_segment']=copy.deepcopy(native_record)
            detail['applied_reused_native']=True
        return applied,rejected,diagnostic
    except Exception as error:
        raise OracleMotionGuardError(type(error).__name__+': '+str(error),diagnostic) from error
