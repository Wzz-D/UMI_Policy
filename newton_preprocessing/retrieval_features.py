"""The appearance and motion descriptors used for the v1 seven-neighbour vote."""

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def features(v):
    v = unit(v.astype(np.float32))
    parts = []
    for hand, weight in ((0, 0.40), (1, 1.0)):
        before, during, after = v[:, :, hand].transpose(1, 0, 2)
        for component, scale in (
            (before, 0.6),
            (during, 0.4),
            (after, 0.6),
            (after - before, 1.4),
            (during - before, 0.55),
            (after - during, 0.55),
        ):
            parts.append(weight * scale * unit(component))
    return unit(np.concatenate(parts, axis=1))


def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c)) / max(b - a, d - c, 1e-5)
