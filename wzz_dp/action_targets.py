"""Action representations at the policy boundary. Dataset labels stay in physical units."""
import numpy as np
from wzz_dp.data import fit

CHANNELS = {'joint_delta': [9, 10, 22, 23], 'adc_delta': [11, 12, 24, 25]}
COMBINED = 'joint_adc_delta'
MODES = ('absolute', *CHANNELS, COMBINED, 'joint_force_delta')


def components(mode):
    if mode == 'absolute':
        return ()
    if mode in (COMBINED, 'joint_force_delta'):
        return tuple(CHANNELS)
    if mode not in CHANNELS:
        raise ValueError(mode)
    return (mode,)


def anchor_values(mode, current_state, history):
    if mode == 'joint_delta':
        return current_state[:, [9, 10, 20, 21]]
    if mode == 'adc_delta':
        return history[:, :, -1]
    raise ValueError(mode)


def transform(action, batch, mode, *, decode=False):
    if mode == 'absolute':
        return action
    result = action.clone()
    for part in components(mode):
        cols = CHANNELS[part]
        anchor = anchor_values(part, batch['state'][:, -1], batch['hist'])[:, None, :]
        values = action[..., cols]
        result[..., cols] = values + anchor if decode else values - anchor
    return result


def fit_targets(dataset, mode):
    stats = fit(dataset)
    for part in components(mode):
        fit_delta_channels(dataset, stats, part)
    return stats


def fit_delta_channels(dataset, stats, mode):
    cols = CHANNELS[mode]
    lows, highs = [], []
    for record in dataset.records:
        if not len(record['anchor']):
            continue
        anchor = anchor_values(mode, record['state'][record['anchor']], record['hist'])
        delta = record['action'][..., cols] - anchor[:, None, :]
        lows.append(delta.min(axis=(0, 1)))
        highs.append(delta.max(axis=(0, 1)))
    lo, hi = np.min(lows, axis=0), np.max(highs, axis=0)
    center, scale = (hi + lo) / 2, (hi - lo) / 2
    scale[scale < 1e-6] = 1
    for i, col in enumerate(cols):
        stats['action']['center'][col] = float(center[i])
        stats['action']['scale'][col] = float(scale[i])
