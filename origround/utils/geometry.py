# Copyright (c) Facebook, Inc. and its affiliates.
# 
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
import os
import json

def axis_aligned_box_iou(corners1, corners2):
    """Return IoU for two axis-aligned boxes represented by eight corners."""
    min1, max1 = corners1.min(axis=0), corners1.max(axis=0)
    min2, max2 = corners2.min(axis=0), corners2.max(axis=0)
    intersection_size = np.maximum(np.minimum(max1, max2) - np.maximum(min1, min2), 0)
    intersection_volume = np.prod(intersection_size)
    volume1 = np.prod(max1 - min1)
    volume2 = np.prod(max2 - min2)
    return intersection_volume / (volume1 + volume2 - intersection_volume + 1e-8)

def construct_bbox_corners(center, box_size):
    sx, sy, sz = box_size
    x_corners = [sx/2, sx/2, -sx/2, -sx/2, sx/2, sx/2, -sx/2, -sx/2]
    y_corners = [sy/2, -sy/2, -sy/2, sy/2, sy/2, -sy/2, -sy/2, sy/2]
    z_corners = [sz/2, sz/2, sz/2, sz/2, -sz/2, -sz/2, -sz/2, -sz/2]
    corners_3d = np.vstack([x_corners, y_corners, z_corners])
    corners_3d[0,:] = corners_3d[0,:] + center[0];
    corners_3d[1,:] = corners_3d[1,:] + center[1];
    corners_3d[2,:] = corners_3d[2,:] + center[2];
    corners_3d = np.transpose(corners_3d)

    return corners_3d

def convert_pc_to_box(obj_pc):
    xmin = np.min(obj_pc[:,0])
    ymin = np.min(obj_pc[:,1])
    zmin = np.min(obj_pc[:,2])
    xmax = np.max(obj_pc[:,0])
    ymax = np.max(obj_pc[:,1])
    zmax = np.max(obj_pc[:,2])
    center = [(xmin+xmax)/2, (ymin+ymax)/2, (zmin+zmax)/2]
    box_size = [xmax-xmin, ymax-ymin, zmax-zmin]
    return center, box_size

def is_explicitly_view_dependent(tokens):
    """
    :return: a boolean mask
    """
    target_words = {'front', 'behind', 'back', 'right', 'left', 'facing', 'leftmost', 'rightmost',
                    'looking', 'across'}
    for token in tokens:
        if token in target_words:
            return True
    return False


def load_pc(scan_id, keep_background=False, scan_dir=None, *, cloud=None, labels=None):
    """Return GT boxes in object-ID order, optionally reusing a loaded scene."""
    if scan_dir is None:
        scan_dir = os.path.join(os.getenv("ORIGROUND_REFERIT3D_ROOT", "data/referit3d"), "scan_data")
    if cloud is None:
        cloud = torch.load(
            os.path.join(scan_dir, 'pcd_with_global_alignment', f'{scan_id}.pth'),
            map_location="cpu", weights_only=False,
        )
    pcds, instance_labels = cloud[0], cloud[-1]
    if labels is None:
        with open(os.path.join(scan_dir, 'instance_id_to_name', f'{scan_id}.json')) as handle:
            labels = json.load(handle)

    batch_labels = []
    inst_locs = []
    obj_ids = []
    for i, obj_label in enumerate(labels):
        if (not keep_background) and obj_label in ['wall', 'floor', 'ceiling']:
            continue
        mask = instance_labels == i
        assert np.sum(mask) > 0, 'scan: %s, obj %d' % (scan_id, i)
        obj_pcd = pcds[mask]
        obj_center = (obj_pcd[:, :3].max(0) + obj_pcd[:, :3].min(0)) / 2
        obj_size = obj_pcd[:, :3].max(0) - obj_pcd[:, :3].min(0)
        inst_locs.append(np.concatenate([obj_center, obj_size], 0))

        batch_labels.append(obj_label)
        obj_ids.append(i)

    return batch_labels, obj_ids, inst_locs
