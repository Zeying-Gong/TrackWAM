"""Private oracle projection: remove only the original positive-step deadzone.

Compile a separate copy of the pinned, user-owned FLUX method with exactly one
AST condition replaced. The original module/class/method is never monkeypatched.
Every nonzero float32 XY request reaches the otherwise unchanged native routine;
this does not guarantee a positive projected displacement.
"""
import ast
import hashlib
import inspect
import math
from pathlib import Path
import textwrap

import numpy as np

POLICY='private_oracle_native_projection_zero_float32_xy_step_only'
NATIVE_SOURCE_SHA256='9aef78248b5643ad8856a2489630b478fd2d08930ee751cbbe3e1e997cd3aab8'
NATIVE_METHOD_SHA256='da7add468fc1438a69fdcf51916fa52075ccdb03b206c4ca9da0b4a0af6bcffe'
_CACHE={}


def build_projection(native_method):
    if native_method in _CACHE:
        return _CACHE[native_method]
    source_path=Path(inspect.getsourcefile(native_method))
    source_sha=hashlib.sha256(source_path.read_bytes()).hexdigest()
    source=textwrap.dedent(inspect.getsource(native_method))
    method_sha=hashlib.sha256(source.encode()).hexdigest()
    if source_sha!=NATIVE_SOURCE_SHA256 or method_sha!=NATIVE_METHOD_SHA256:
        raise RuntimeError('Native projection identity changed; reviewed single-condition repair cannot apply')
    tree=ast.parse(source)
    expected=ast.dump(ast.parse('step_len < min_motion_step',mode='eval').body,include_attributes=False)
    replacements=[node for node in ast.walk(tree) if isinstance(node,ast.If)
        and ast.dump(node.test,include_attributes=False)==expected]
    if len(tree.body)!=1 or len(replacements)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
        raise RuntimeError('Native projection deadzone condition is not unique')
    replacements[0].test=ast.parse('step_len == 0.0',mode='eval').body
    ast.fix_missing_locations(tree)
    namespace=dict(native_method.__globals__)
    exec(compile(tree,'<private-oracle-zero-step-native-projection>','exec'),namespace)
    repaired=namespace[native_method.__name__]
    identity=dict(policy=POLICY,native_source_sha256=source_sha,native_method_sha256=method_sha,
        original_condition='step_len < min_motion_step',replacement_condition='step_len == 0.0',
        replaced_conditions=1,original_method_unchanged=True)
    _CACHE[native_method]=(repaired,identity)
    return _CACHE[native_method]


def project_with_zero_step_only(native_method,owner,current,desired,direction,mode):
    repaired,identity=build_projection(native_method)
    current32=np.asarray(current,dtype=np.float32);desired32=np.asarray(desired,dtype=np.float32)
    epsilon=float(owner.stuck_move_eps)
    if (current32.shape!=(3,) or desired32.shape!=(3,)
            or not np.isfinite(current32).all() or not np.isfinite(desired32).all()
            or not math.isfinite(epsilon) or epsilon<0.):
        raise ValueError('Invalid actual small-step projection inputs')
    step=float(np.linalg.norm(desired32[:2]-current32[:2]));old_limit=max(.002,epsilon*.2)
    diagnostic=dict(identity,stuck_move_epsilon_m=epsilon,original_min_motion_step_m=old_limit,
        requested_float32_xy_step_m=step,exact_zero_xy_step=step==0.,
        original_positive_deadzone_would_skip=0.<step<old_limit,
        navmesh_available=owner.navmesh is not None)
    result,rejected=repaired(owner,current,desired,direction,mode)
    return result,rejected,diagnostic
