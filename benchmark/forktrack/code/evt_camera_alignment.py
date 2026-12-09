"""EVT Spot jaw RGB calibration mapped from Y-up Habitat to Z-up Go2."""
import json,math
from pathlib import Path
import numpy as np
PROFILE='evt_spot_jaw_rgb_640x480_v1'
# Original Spot Ry(-1.571) points -Z optical toward body +X, with tiny yaw.
YAW=-(1.571-math.pi/2)
def configure(c):
    c.CAM_W,c.CAM_H=640,480
    c._preset=dict(c._preset)
    c._preset['cam_trans']=[.24,0.,.32]  # .72m ground height minus .40m Go2 root

def apply_and_verify(c,cam,robot,out):
    q=np.asarray(c.make_policy_cam_orientation(0.),dtype=float)
    w,x,y,z=q;cw,sz=math.cos(YAW/2),math.sin(YAW/2)
    q=np.array([cw*w-sz*z,cw*x-sz*y,cw*y+sz*x,cw*z+sz*w])
    cam.set_local_pose(translation=np.array([.24,0.,.32]),orientation=q,camera_axes='ros')
    stage=c.omni.usd.get_context().get_stage();prim=stage.GetPrimAtPath(cam.prim_path)
    geometry=c.UsdGeom.Camera(prim);f=float(geometry.GetFocalLengthAttr().Get())
    geometry.GetHorizontalApertureAttr().Set(2*f)
    geometry.GetVerticalApertureAttr().Set(1.5*f)
    geometry.GetHorizontalApertureOffsetAttr().Set(0.)
    geometry.GetVerticalApertureOffsetAttr().Set(0.)
    pos,yaw=c.get_robot_pose(robot)
    tf=c.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(c.Usd.TimeCode.Default())
    eye=np.asarray(tf.ExtractTranslation());expected=np.asarray(pos)+np.array([.24*math.cos(yaw),.24*math.sin(yaw),.32])
    forward=np.array(tf.TransformDir(c.Gf.Vec3d(0,0,-1)));forward/=np.linalg.norm(forward)
    desired=np.array([math.cos(yaw+YAW),math.sin(yaw+YAW),0.])
    up=np.array(tf.TransformDir(c.Gf.Vec3d(0,1,0)));up/=np.linalg.norm(up)
    error=float(np.linalg.norm(eye-expected));angular=math.degrees(math.acos(float(np.clip(forward@desired,-1,1))))
    assert error<1e-5,(eye.tolist(),expected.tolist())
    assert angular<.01,(forward.tolist(),desired.tolist(),angular)
    assert float(up[2])>.99999,up.tolist()
    assert tuple(cam.get_resolution())==(640,480)
    record=dict(profile=PROFILE,resolution=[640,480],horizontal_fov_degrees=90.,vertical_fov_degrees=math.degrees(2*math.atan(.75)),
       fx_pixels=320.,fy_pixels=320.,body_ground_camera_offset_flu_m=[.24,0.,.72],go2_root_camera_offset_flu_m=[.24,0.,.32],
       yaw_offset_rad=YAW,pitch_degrees=0.,actual_world_position=eye.tolist(),actual_forward=forward.tolist(),actual_up=up.tolist(),
       position_error_m=error,orientation_error_deg=angular,source='EVT Spot jaw_rgb config and Spot base_offset; no crop or video pixel edits')
    p=Path(out)/'private/camera_alignment.json';p.write_text(json.dumps(record,indent=2));print('EVT_CAMERA_ALIGNMENT '+json.dumps(record),flush=True)
    return record
