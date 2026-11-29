"""Paired paper action-timing and force ablation on two GPUs per policy."""
import argparse
import contextlib
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from paper_generation import ActionGeneration

from opening_cache import OUT, Cached
from opening_full import Model, STATE, atomic_torch, augment, digest, restore, rng, save, schedule
from newton_overfit import errors

ARMS = {"A": (True, False), "B": (True, True), "C": (False, False), "D": (False, True)}
GEN = 42
VISION_LR = 2.309401076758503e-5
POLICY_LR = 4.618802153517006e-4


class Paper(Cached):
    def __init__(self,split,force,old=False):
        manifest=json.loads((OUT/"windows.json").read_bytes())
        super().__init__(split,manifest[split])
        self.force=force
        self.old=old
        self.last=np.concatenate([np.load(OUT/"cache"/split/e["session"].replace("/","_")/"last1600.npy")
                                  for e in self.entries])

    def __getitem__(self,i):
        b=super().__getitem__(i)
        seq=b["action"]
        b["current"]=seq[0].copy()
        if self.old:
            seq=np.concatenate([seq[1:],self.last[i:i+1]])
        if not self.force:
            del b["force_N"]
            seq=seq.reshape(16,2,13)[...,:11].reshape(16,22)
            b["current"]=b["current"].reshape(2,13)[:,:11].reshape(22)
        b["action"]=seq
        return b


def fit_stats():
    manifest=json.loads((OUT/"windows.json").read_bytes())
    sums={}
    for e in manifest["train"]:
        path=OUT/"cache/train"/e["session"].replace("/","_")/"rows.npz"
        with np.load(path) as src:
            for k in (*STATE,"force_N","action"):
                a=src[k].astype("float64")
                if k=="action":
                    a=a[:,1:]  # Shared future labels only, identical scale for both time grids.
                width={"own_pose9":18,"right_in_left":9,"joint_delta_deg":4,"joint_now_deg":4,
                       "force_N":4,"action":26}[k]
                x=a.reshape(-1,width)
                n,s,ss=sums.get(k,(0,0,0))
                sums[k]=(n+len(x),s+x.sum(0),ss+(x*x).sum(0))
    stats={}
    for k,(n,s,ss) in sums.items():
        mean=s/n
        stats[k]=dict(mean=mean.tolist(),std=np.sqrt(np.maximum(0,ss/n-mean**2)).tolist(),count=n)
    save(OUT/"train_stats.json",stats)


class Codec:
    def __init__(self,force,old=False):
        self.force=force
        self.old=old
        self.cols=list(range(26)) if force else [*range(11),*range(13,24)]
        self.stats={}
        for k,field in json.loads((OUT/"train_stats.json").read_bytes()).items():
            mean,std=[torch.tensor(field[n],device="cuda") for n in ("mean","std")]
            if k=="action": mean,std=mean[self.cols],std[self.cols]
            self.stats[k]=(mean,torch.where(std<1e-7,1.,std))

    def normalize(self,key,value):
        mean,std=self.stats[key]
        return (value.cuda(non_blocking=True).reshape(len(value),-1,len(mean))-mean)/std

    def observations(self,b,train):
        image=b["image"].cuda(non_blocking=True)
        if train: image=augment(image)
        obs=dict(image=image.flatten(1,2),state=torch.cat([self.normalize(k,b[k]).flatten(1) for k in STATE],dim=1))
        if self.force: obs["force"]=self.normalize("force_N",b["force_N"])
        return obs

    def batch(self,b,train):
        return self.observations(b,train),self.normalize("action",b["action"])

    def noise(self,size,generator=None):
        # Couple initial noise across arms at matching physical times and channels.
        full=torch.randn((size,17,26),device="cuda",generator=generator)
        return full[:,int(self.old):int(self.old)+16,self.cols]


def physical(x,codec):
    y=x.reshape(len(x),16,2,-1)
    if not codec.force:
        y=np.pad(y,((0,0),(0,0),(0,0),(0,2)))
    return y.reshape(len(x),16,26)


@torch.no_grad()
def evaluate_shard(ds,ids,net,codec,generation,rank,calls):
    net.eval()
    # Stream sufficient statistics to keep full-set validation memory bounded.
    acc=torch.zeros((2,15,2,4),dtype=torch.float64,device="cuda")
    sampler=np.asarray(ids)[rank::2]
    gen=torch.Generator(device="cuda").manual_seed(1042+rank)
    grid=generation.sampling_grid(calls,"cuda")
    for b in DataLoader(ds,batch_size=32,sampler=sampler,num_workers=2):
        obs,y=codec.batch(b,False)
        x=codec.noise(len(y),gen)
        x=generation.sample(net,obs,x,grid)
        mean,std=codec.stats["action"]
        pred=physical((x*std+mean).cpu().numpy(),codec)
        gt=physical(b["action"].numpy(),codec)
        current=physical(np.repeat(b["current"].numpy()[:,None],16,1),codec)
        if codec.old:
            # errors() discards index zero; align old indices 0..14 to new indices 1..15.
            pred=np.concatenate([current[:,:1],pred[:,:15]],1)
            gt=np.concatenate([current[:,:1],gt[:,:15]],1)
        for j,p in enumerate((pred,current)):
            acc[j]+=torch.from_numpy(errors(p,gt).sum(0)).cuda()
    return acc


def physical_metrics(acc,count,force):
    pred,hold=acc.cpu().numpy()/count
    ratio=pred[1,:,:3]/np.maximum(hold[1,:,:3],1e-9)
    score=float(ratio.mean())
    n=4 if force else 3
    return dict(windows=count,score_200ms=score,metrics=["mm","rotation_deg","joint_deg","N"][:n],
                common_horizon_score=float((pred[:,:,:3].mean(0)/np.maximum(hold[:,:,:3].mean(0),1e-9)).mean()),
                by_step=pred[:,:,:n].tolist(),hold_by_step=hold[:,:,:n].tolist())


def evaluate(ds,ids,net,codec,generation,rank,path):
    acc=evaluate_shard(ds,ids,net,codec,generation,rank,16)
    dist.all_reduce(acc)
    result=physical_metrics(acc,len(ids),codec.force)
    if rank==0:
        save(path,result)
    return result["score_200ms"]


def train(arm,method="diffusion",preflight=None):
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",device_id=torch.device("cuda",rank))
    assert dist.get_world_size()==2
    torch.manual_seed(GEN)
    torch.set_num_threads(2)
    force,old=ARMS[arm]
    folder=OUT/(arm if method=="diffusion" else "FM-"+arm)
    folder.mkdir(exist_ok=True)
    tr=Paper("train",force,old)
    val=Paper("validation",force,old)
    codec=Codec(force,old)
    net=Model("dino","unet",sum(tr.values[k][0].size for k in STATE),with_force=force).cuda()
    ddp=DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    opt=torch.optim.AdamW([{"params":net.vision.parameters()},{"params":[p for k,p in net.named_parameters()
        if not k.startswith("vision.")]}],weight_decay=1e-6)
    generation=ActionGeneration(method)
    cfg=dict(arm=arm,force_in=force,force_out=force,action_width=len(codec.cols),start_ms=int(old)*100,
             global_batch=128,micro=32,world=2,vision_lr=VISION_LR,policy_lr=POLICY_LR,seed=GEN,
             windows_sha=digest(OUT/"windows.json"),stats_sha=digest(OUT/"train_stats.json"),
             max_epochs=150,monitor="validation_200ms_common_pose_and_joint",weight_decay=1e-6)
    if method=="flow_matching":
        cfg.update(method=method,solver="euler",calls=16,time_scale=49,source="standard_normal",
                   path="linear",time_distribution="uniform")
    torch.manual_seed(GEN+rank)
    if preflight is not None:
        from paper_flow_check import preflight_check
        preflight_check(preflight,folder,ddp,opt,codec,generation,tr,rank,cfg)
        dist.destroy_process_group()
        return
    start,best,stale,worse,prev,stop=1,float("inf"),0,0,float("inf"),False
    last=folder/"last.pt"
    if last.is_file():
        ck=torch.load(last,map_location="cpu",weights_only=False,mmap=True)
        assert ck["config"]==cfg
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        restore(ck["rng"][rank])
        start=ck["epoch"]+1
        best,stale,worse,prev,stop=ck["review"]
        del ck
    if rank==0: save(folder/"config.json",cfg)
    probe=np.sort(np.random.default_rng(GEN).choice(len(tr),2048,replace=False))
    for epoch in range(start,151):
        if stop: break
        order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(GEN+epoch)).numpy()
        batches=list(np.array_split(order, [*range(128,len(order),128)]))
        # If the tail is a singleton, give the penultimate batch one fewer example.
        if len(batches[-1])==1:
            batches[-2],batches[-1]=batches[-2][:-1],np.r_[batches[-2][-1:],batches[-1]]
        loader=DataLoader(tr,batch_sampler=[a[rank::2] for a in batches],num_workers=3,pin_memory=True,
                          generator=torch.Generator().manual_seed(GEN+epoch))
        loss_sum=torch.zeros((),device="cuda")
        ddp.train()
        begin=time.monotonic()
        for j,b in enumerate(loader):
            size=len(b["action"])
            for g,lr in zip(opt.param_groups,(VISION_LR,POLICY_LR)):
                g["lr"]=lr*schedule(epoch-1+(j+1)/len(batches))
            opt.zero_grad(set_to_none=True)
            for lo in range(0,size,32):
                hi=min(size,lo+32)
                sync=ddp.no_sync() if hi<size else contextlib.nullcontext()
                with sync:
                    obs,y=codec.batch({k:v[lo:hi] for k,v in b.items()},True)
                    noisy,t,target=generation.training_example(y,codec)
                    with torch.autocast("cuda",torch.bfloat16):
                        loss=F.mse_loss(ddp(obs,noisy,t).float(),target)
                    (loss*(2*len(y)/len(batches[j]))).backward()
                    loss_sum+=loss.detach()*len(y)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            if rank==0 and j%200==0: print("TRAIN",folder.name,epoch,j,len(batches),loss.detach().item(),flush=True)
        dist.all_reduce(loss_sum)
        if rank==0: save(folder/f"epoch-{epoch}.json",dict(loss=loss_sum.item()/len(tr),seconds=time.monotonic()-begin))
        if epoch==1 or epoch%15==0:
            formal=epoch!=1
            v=evaluate(val,np.arange(len(val)) if formal else np.arange(512),net,codec,generation,rank,folder/f"val-{epoch}.json")
            p=evaluate(tr,probe if formal else probe[:512],net,codec,generation,rank,folder/f"train-{epoch}.json")
            if formal:
                stale=stale+1 if v>best*.99 else 0
                worse=worse+1 if v>=best*1.05 and p<prev else 0
                if v<best:
                    best=v
                    if rank==0: atomic_torch(folder/"best.pt",dict(net=net.state_dict(),epoch=epoch,config=cfg))
                prev=p
                stop=(epoch>=60 and stale>=3) or worse>=2
        states=[None]*2
        dist.all_gather_object(states,rng())
        if rank==0:
            atomic_torch(last,dict(epoch=epoch,net=net.state_dict(),opt=opt.state_dict(),config=cfg,
                                   review=[best,stale,worse,prev,stop],rng=states))
        dist.barrier()
    if not (folder/"test-final.json").is_file():
        ck=torch.load(folder/"best.pt",map_location="cpu",mmap=True,weights_only=False)
        net.load_state_dict(ck["net"])
        test=Paper("test",force,old)
        evaluate(test,np.arange(len(test)),net,codec,generation,rank,folder/"test-final.json")
    if rank==0 and not (folder/"completed.json").exists():
        ck=torch.load(folder/"best.pt",map_location="cpu",mmap=True,weights_only=False)
        save(folder/"completed.json",dict(best_epoch=ck["epoch"],validation=best))
    dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["stats",*ARMS])
    parser.add_argument("--method",choices=["diffusion","flow_matching"],default="diffusion")
    parser.add_argument("--preflight",choices=["save","reload"])
    args=parser.parse_args()
    if (args.method=="flow_matching" or args.preflight) and args.mode not in ("A","C"):
        parser.error("Flow matching and preflight require a current-anchor A or C configuration")
    if args.preflight and args.method!="flow_matching":
        parser.error("The flow preflight requires --method flow_matching")
    if args.mode=="stats": fit_stats()
    else: train(args.mode,args.method,args.preflight)
