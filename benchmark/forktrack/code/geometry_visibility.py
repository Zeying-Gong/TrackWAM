"""Frozen collision-mesh proxy annotations; never RGB-exact visibility truth."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np

VISIBILITY_ANNOTATION = dict(
    version=1,
    selected_source='same_main_camera_frozen_RTX_geometry_depth_pass_instance_ids',
    static_occluder_prim='/World/scene_collision',
    static_occluder_visibility='inherited',
    rgb_source='normal_3DGS_pass',
    third_source='normal_3DGS_pass',
    proxy_geometry=True,
    rgb_exact_pixel_ground_truth=False,
    scope='collision_mesh_proxy_visibility_not_exact_3DGS_RGB_silhouette',
    normal_pass_masks_retained=True,
    target_only_masks_retained=True,
    copied_before_subsequent_render=True,
)


def masks_from_instance_ids(instance_ids, labels, paths):
    pixels=np.asarray(instance_ids)
    if pixels.ndim!=2 or pixels.dtype.kind not in 'iu':
        raise ValueError('Instance segmentation must be a 2D integer array')
    return {name:np.isin(pixels,[int(i) for i,prim in labels.items()
            if isinstance(prim,str) and (prim==path or prim.startswith(path+'/'))]).copy()
            for name,path in paths.items()}


def copied_segmentation(frame,paths):
    """Detach both ID buffer and labels from renderer-owned mutable storage."""
    pixels=np.asarray(frame['data']).squeeze().copy()
    labels=copy.deepcopy(frame['info']['idToLabels'])
    return masks_from_instance_ids(pixels,labels,paths),labels,pixels


def file_binding(path,root):
    path,root=Path(path),Path(root)
    return dict(path=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size)


def write_visibility_evidence(root,step,target,paths,passes,normal_masks,selected_masks,
                              normal_ids,geometry_ids,amodal_ids):
    """Keep raw pass buffers and bind them to saved RGB/depth/selected masks."""
    root=Path(root)
    raw=root/'private'/f'{step:05d}_mask_passes.npz'
    arrays=dict(normal_instance_ids=normal_ids.copy(),geometry_instance_ids=geometry_ids.copy(),
                target_only_instance_ids=amodal_ids.copy())
    arrays.update({'normal_mask__'+name:mask.copy() for name,mask in normal_masks.items()})
    np.savez_compressed(raw,**arrays)
    counts={name:dict(normal_pixels=int(normal_masks[name].sum()),
        geometry_pixels=int(selected_masks[name].sum()),
        normal_only_pixels=int((normal_masks[name]&~selected_masks[name]).sum()),
        geometry_only_pixels=int((selected_masks[name]&~normal_masks[name]).sum())) for name in paths}
    files={name:file_binding(path,root) for name,path in dict(
        rgb=root/'public'/f'{step:05d}.png',depth=root/'private'/f'{step:05d}_depth.npy',
        selected_masks=root/'private'/f'{step:05d}_masks.npz',raw_passes=raw).items()}
    evidence=dict(version=1,step=step,target=target,character_paths=paths,
        annotation=copy.deepcopy(VISIBILITY_ANNOTATION),passes=passes,counts=counts,files=files)
    destination=root/'private'/f'{step:05d}_mask_evidence.json'
    destination.write_text(json.dumps(evidence,indent=2,allow_nan=False))
    return file_binding(destination,root)
