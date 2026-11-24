"""Causal right-wrist features and physical first-step training loss for open-cap experiments."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F


def increments(poses):
    """Return three body-frame incremental translations (m) and rotation vectors (rad)."""
    poses = np.asarray(poses, dtype='d')
    a, b = poses[..., 3:6], poses[..., 6:9]
    rotation = np.stack((a, b, np.cross(a, b)), axis=-1)
    inverse = rotation[..., :-1, :, :].swapaxes(-1,-2)
    translation = (inverse @ np.diff(poses[..., :3], axis=-2)[..., None])[..., 0]
    relative = inverse @ rotation[..., 1:, :, :]
    rotvec = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(translation.shape)
    return np.concatenate((translation,rotvec), axis=-1).astype('f')


def attach_history(dataset, path):
    if path is None:
        raise ValueError('The right-first experiment requires a reviewed history index')
    valid = []
    with np.load(path, allow_pickle=False) as archive:
        for name,record in zip(dataset.names,dataset.records):
            grid=record['grid']
            span=archive[name]
            if len(span)!=len(grid) or not np.array_equal(archive[name+'_bounds'],grid[[0,-1]]):
                raise ValueError('History and numeric grids differ for '+name)
            anchor=record['anchor']
            lengths=span[anchor]
            if np.any(lengths<2):
                raise ValueError('Two-frame observation integrity failure for '+name)
            indices=anchor[:,None]-np.minimum(np.arange(3,-1,-1)[None,:],lengths[:,None]-1)
            record['motion']=increments(record['state'][indices,11:20]).reshape(len(anchor),18)
            record['history_complete']=lengths>=4
            valid.append(record['history_complete'])
    return np.flatnonzero(np.concatenate(valid))


def motion_stats(dataset):
    samples=np.concatenate([r['motion'][r['history_complete']] for r in dataset.records])
    return dict(center=samples.mean(0,dtype='d').tolist(),
                scale=np.maximum(samples.std(0,dtype='d'),1e-6).tolist())


def rotation6(x):
    first=F.normalize(x[..., :3],dim=-1)
    second=x[..., 3:6]
    second=F.normalize(second-(second*first).sum(-1,keepdim=True)*first,dim=-1)
    return torch.stack((first,second,torch.linalg.cross(first,second)),dim=-1)


def physical_loss(estimate,target,normalizer):
    """Dimensionless smooth L1 of 3D Euclidean distance and SO(3) geodesic angle."""
    with torch.autocast(device_type=estimate.device.type, enabled=False):
        a=normalizer.decode(estimate[:,0].float())
        b=normalizer.decode(target[:,0].float())
        distance=(a[:,13:16]-b[:,13:16]).norm(dim=-1)/.002
        diff=rotation6(a[:,16:22]).transpose(-1,-2) @ rotation6(b[:,16:22])
        skew=diff-diff.transpose(-1,-2)
        sine=torch.stack((skew[:,2,1],skew[:,0,2],skew[:,1,0]),-1).norm(dim=-1)*.5
        cosine=(diff.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5
        angle=torch.atan2(sine,cosine)/np.deg2rad(.5)
        terms=torch.stack((distance,angle))
        return F.smooth_l1_loss(terms,torch.zeros_like(terms))
