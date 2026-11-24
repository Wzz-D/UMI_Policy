"""Causal history attachment and exposure-aligned schedules for the open-cap sweep."""
import hashlib
import math

import numpy as np
import torch

from wzz_dp.right_first import increments

HISTORIES = ((1,0),(2,1,0),(6,0),(6,3,0),(6,1,0))
REFERENCE_BATCH = 12
SCHEDULE_DRAWS = 480_000
WARMUP_DRAWS = 12_000
WINDOW_DOMAIN = 0x57494E44
STATIC_DOMAIN = 0x53544154


def stream_mapping(seed):
    return dict(version=2,training_seed=seed,reference_block_size=REFERENCE_BATCH,
                source='torch.manual_seed(42 + block)' if seed==42 else 'numpy.Philox([window_domain, training_seed, block])',
                window_domain=None if seed==42 else WINDOW_DOMAIN,static_replacement_domain=STATIC_DOMAIN)


def validate_lags(lags):
    values=tuple(int(x) for x in lags)
    if values not in HISTORIES:
        raise ValueError(f'Unknown observation lags {values}; allowed: {HISTORIES}')
    return values


def attach(ds, path, obs_lags, right_first=None, exclude_static=False):
    lags=validate_lags(obs_lags)
    if path is None:
        raise ValueError('An episode history sweep index is required')
    training=[]
    with np.load(path,allow_pickle=False) as index:
        cache_hash = hashlib.sha256((ds.cache/'index.json').read_bytes()).hexdigest()
        if str(index['cache_sha256'])!=cache_hash or int(index['format_version'])!=2:
            raise ValueError('Sweep index source or format mismatch')
        for name,record in zip(ds.names,ds.records):
            base=f'{ds.variant}/{name}/'
            ids=record['anchor']
            if not np.array_equal(index[base+'bounds'],record['grid'][[0,-1]]):
                raise ValueError('Sweep index and numeric grid disagree for '+name)
            start=index[base+'start'][ids]
            if np.any(start<0) or np.any(start>ids):
                raise ValueError('Missing episode assignment for '+name)
            cutoff=index[base+'camera'][ids]
            idx=ids[:,None]-np.array(lags)
            pose=index[base+'pose'][ids]
            joint=index[base+'joint'][ids]
            record['state_ticks']=np.where(pose[:,None]>=0,np.maximum(idx,pose[:,None]),-1)
            record['joint_ticks']=np.where(joint[:,None,:]>=0,np.maximum(idx[:,:,None],joint[:,None,:]),-1)
            frame_ticks=np.maximum(idx[:,:,None],cutoff[:,None,:]).clip(min=0)
            frames=record['refs'][frame_ticks,np.arange(2)]
            record['rgb_times']=np.where(cutoff[:,None,:]>=0,frames,-1)
            record['force_lengths']=index[base+'force'][ids]
            mask=index[base+'complete'][ids]
            record['history_complete']=mask
            record['stationary']=index[base+'static'][ids]
            if right_first=='motion':
                motion=np.zeros((len(ids),18),dtype='f')
                valid_pose=pose>=0
                if valid_pose.any():
                    dense=np.maximum(ids[valid_pose,None]-np.arange(3,-1,-1),pose[valid_pose,None])
                    motion[valid_pose]=increments(record['state'][dense,11:20]).reshape(-1,18)
                record['motion']=motion
            training.append(mask & ~record['stationary'] if exclude_static else mask)
    return np.flatnonzero(np.concatenate(training))


def batches(length, batch_size, seed, start, stop):
    """Slice one reference stream by absolute draw position, including on resume."""
    cursor=start*batch_size
    end=stop*batch_size
    pending=[]
    while cursor<end:
        group,offset=divmod(cursor,REFERENCE_BATCH)
        if seed==42:
            rng=torch.Generator().manual_seed(seed+group)
            block=torch.randint(length,(REFERENCE_BATCH,),generator=rng).tolist()
        else:
            rng=np.random.Generator(np.random.Philox([WINDOW_DOMAIN,seed,group]))
            block=rng.integers(length,size=REFERENCE_BATCH).tolist()
        take=min(end-cursor,REFERENCE_BATCH-offset,batch_size-len(pending))
        pending.extend(block[offset:offset+take])
        cursor+=take
        if len(pending)==batch_size:
            yield pending
            pending=[]


class PairedDraws:
    """A control draw is retained unless this ablation excludes its stationary anchor."""
    def __init__(self, indices, stationary, seed, draws, exclude_static):
        self.indices=np.asarray(indices,dtype=np.int64)
        self.mapping=stream_mapping(seed)
        stationary=np.asarray(stationary,dtype=bool)
        if stationary.shape!=self.indices.shape or draws<=0:
            raise ValueError('Expected a stationary mask on the full common training subset')
        self.reference=np.fromiter((i for block in batches(len(indices),REFERENCE_BATCH,seed,0,
                math.ceil(draws/REFERENCE_BATCH)) for i in block),dtype=np.int64)[:draws]
        self.hits=np.flatnonzero(stationary[self.reference])
        self.exclude_static=exclude_static
        self.selected=self.reference
        if exclude_static:
            eligible=np.flatnonzero(~stationary)
            if not len(eligible):
                raise ValueError('The stationary filter removed every eligible window')
            self.selected=self.reference.copy()
            for pos in self.hits:
                # An independent, position-addressed draw leaves all other samples and RNG states intact.
                rng=np.random.Generator(np.random.Philox([STATIC_DOMAIN,seed,int(pos)]))
                self.selected[pos]=eligible[rng.integers(len(eligible))]

    def batches(self,batch_size,start,stop):
        if not 0<=start<stop or stop*batch_size>len(self.selected):
            raise ValueError('Batch range exceeds the prepared draw prefix')
        for step in range(start,stop):
            yield self.selected[step*batch_size:(step+1)*batch_size].tolist()

    def hit_count(self,draws):
        return int(np.searchsorted(self.hits,draws))

    def audit(self,draws):
        """Hash (zero-based draw position, original dataset row) for every shared moving sample."""
        if not 0<=draws<=len(self.selected):
            raise ValueError('Audit exceeds the prepared draw prefix')
        hits=self.hit_count(draws)
        keep=np.ones(draws,dtype=bool)
        keep[self.hits[:hits]]=False
        common=np.column_stack((np.flatnonzero(keep),self.indices[self.selected[:draws][keep]])).astype('<i8')
        digest=lambda x:hashlib.sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()
        return dict(window_stream=self.mapping,draws=draws,stationary_draws_in_control=hits,replaced_draws=hits if self.exclude_static else 0,
                    shared_nonstatic_draws=draws-hits,shared_nonstatic_draws_sha256=digest(common),
                    control_draws_sha256=digest(self.reference[:draws]),actual_draws_sha256=digest(self.selected[:draws]))


def lr_factor(n,batch_size):
    draws=n*batch_size
    if draws<WARMUP_DRAWS:
        return (draws+REFERENCE_BATCH)/WARMUP_DRAWS
    progress=(draws-WARMUP_DRAWS)/(SCHEDULE_DRAWS-WARMUP_DRAWS)
    return .05+.95*(1+math.cos(math.pi*progress))/2


class EpochWindows:
    """A deterministic permutation per epoch, including its final short batch."""

    def __init__(self, indices, batch, seed, epochs):
        self.size = len(indices)
        self.seed = seed
        self.batch = batch
        self.epochs = epochs
        self.steps_per_epoch = math.ceil(self.size / batch)
        self.steps = self.steps_per_epoch * epochs
        self.mapping = dict(version=1, sampler='philox_epoch_permutation', seed=seed,
                            indices_sha256=hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest())

    def draws_at(self, step):
        epoch, offset = divmod(step, self.steps_per_epoch)
        return epoch * self.size + offset * self.batch

    def batches(self, batch_size, start, stop):
        if batch_size != self.batch or not 0 <= start < stop <= self.steps:
            raise ValueError('Invalid epoch sampling interval')
        step = start
        while step < stop:
            epoch, offset = divmod(step, self.steps_per_epoch)
            rng = np.random.Generator(np.random.Philox([WINDOW_DOMAIN, self.seed, epoch]))
            permutation = rng.permutation(self.size)
            for i in range(offset, min(self.steps_per_epoch, offset + stop - step)):
                yield permutation[i*self.batch:(i+1)*self.batch].tolist()
                step += 1

    def lr_factor(self, completed):
        count = self.draws_at(min(completed + 1, self.steps))
        warm = 5 * self.size
        if count <= warm:
            return count / warm
        progress = (count - warm) / (self.size * self.epochs - warm)
        return .05 + .95 * (1 + math.cos(math.pi * progress)) / 2

    def audit(self, draws):
        return dict(window_stream=self.mapping, draws=draws, epochs_completed=draws//self.size,
                    offset_in_epoch=draws%self.size, windows_per_epoch=self.size)


def ema_weight(step,batch_size):
    """Match the reference EMA retention over the actual draw interval."""
    if batch_size==REFERENCE_BATCH:
        return max(1e-4,(1+step)**-.75)
    return exposure_ema((step-1)*batch_size,step*batch_size)


def exposure_ema(cursor,end):
    log_retention=0.
    while cursor<end:
        group,offset=divmod(cursor,REFERENCE_BATCH)
        count=min(end-cursor,REFERENCE_BATCH-offset)
        alpha=max(1e-4,(2+group)**-.75)
        log_retention+=count/REFERENCE_BATCH*math.log1p(-alpha)
        cursor+=count
    return -math.expm1(log_retention)
