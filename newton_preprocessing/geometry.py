"""Policy pose is XYZ followed by the first two rotation columns, column by column."""

import numpy as np


def pose9(pos, rot):
    return np.concatenate([pos, rot[..., :, :2].swapaxes(-1, -2).reshape(*pos.shape[:-1], 6)], axis=-1)


def rotation6d_to_matrix(x):
    a, b = np.split(np.asarray(x), 2, axis=-1)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], axis=-1)
