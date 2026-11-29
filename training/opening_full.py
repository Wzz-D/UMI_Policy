"""Eight-GPU full-data bottle-opening training and evaluation."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from diffusers import DDIMScheduler

from opening_cache import ROOT, OUT, Cached
from newton_overfit import Policy, STATE, errors, save


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def augment(image):
    b,t,h = image.shape[:3]
    x = image.permute(0,2,1,5,3,4).reshape(b*h,t*3,224,224).float()/255
    offset = torch.randint(13,(b*h,2),device=x.device)
    axis = ((torch.arange(224,device=x.device)+.5)*(212/224)-.5).clamp(0,211)
    yy,xx = torch.meshgrid(axis,axis,indexing="ij")
    grid = torch.stack((xx,yy),-1)[None]+offset[:,None,None,:]
    x = F.grid_sample(x,(grid+.5)/112-1,align_corners=False,padding_mode="border")
    x = x.reshape(b*h,t,3,224,224)
    factors = .9+.2*torch.rand((3,b*h,1,1,1,1),device=x.device)
    lum = x.new_tensor([.299,.587,.114]).view(1,1,3,1,1)
    x = (x*factors[0]).clamp(0,1)
    gray = (x*lum).sum(2,keepdim=True).mean((-1,-2),keepdim=True)
    x = (gray+(x-gray)*factors[1]).clamp(0,1)
    gray = (x*lum).sum(2,keepdim=True)
    x = (gray+(x-gray)*factors[2]).clamp(0,1)
    use = torch.rand((b*h,1,1,1,1),device=x.device)<.5
    x = (x+torch.randn_like(x)*use*(2/255)).clamp(0,1)
    return (255*x).reshape(b,h,t,3,224,224).permute(0,2,1,4,5,3)


class Codec:
    def __init__(self):
        self.stats = {}
        for key, value in json.loads((ROOT/"train_stats.json").read_bytes())["open"].items():
            mean,std = [torch.tensor(value[k],device="cuda") for k in ("mean","std")]
            self.stats[key] = (mean,torch.where(std<1e-7,1.,std))

    def encode(self,b,training):
        image = b["image"].cuda(non_blocking=True)
        if training:
            image = augment(image)
        def norm(k):
            mean,std = self.stats[k]
            value = b[k].cuda(non_blocking=True).reshape(len(image),-1,len(mean))
            return (value-mean)/std
        return dict(image=image.flatten(1,2),state=torch.cat([norm(k).flatten(1) for k in STATE],1),
                    force=norm("force_N"),action=norm("action"))


class Model(Policy):
    def forward(self,b,noise,steps):
        return self.denoise(noise,steps,self.condition(b))


def schedule(progress):
    if progress<5:
        return progress/5
    return .05+.95*(1+math.cos(math.pi*(progress-5)/145))/2


def rng():
    return (torch.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state())


def restore(states):
    torch.set_rng_state(states[0])
    torch.cuda.set_rng_state(states[1])
    random.setstate(states[2])
    np.random.set_state(states[3])


def atomic_torch(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,path)


def checkpoint(path, model,opt,epoch,state,signature,rank):
    states=[None]*8
    dist.all_gather_object(states,rng())
    if rank==0:
        obj=dict(net=model.module.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                 states=states,review=state,identity=signature,schedule_epoch=epoch,seed=42)
        if path.name=="last.pt" and path.exists():
            previous=path.with_name("previous.tmp")
            previous.unlink(missing_ok=True)
            os.link(path,previous)
            os.replace(previous,path.with_name("previous.pt"))
        atomic_torch(path,obj)
        if path.name=="last.pt" and epoch%15==0:
            review=path.with_name(f"review-{epoch}.pt")
            if not review.exists():
                os.link(path,review)
    dist.barrier()


def fit_batch(ddp,opt,b,codec,scheduler,micro,progress,total):
    for group,peak in zip(opt.param_groups,(2e-5,4e-4)):
        group["lr"]=peak*schedule(progress)
    opt.zero_grad(set_to_none=True)
    loss_sum=torch.zeros((),device="cuda")
    for start in range(0,len(b["action"]),micro):
        stop=min(start+micro,len(b["action"]))
        # The 199-window tail has 24 or 25 examples per rank, with equal accumulation counts.
        sync=contextlib.nullcontext() if stop==len(b["action"]) else ddp.no_sync()
        with sync:
            pack=codec.encode({k:v[start:stop] for k,v in b.items()},True)
            y=pack["action"]
            steps=torch.randint(50,(len(y),),device="cuda")
            noisy=scheduler.add_noise(y,torch.randn_like(y),steps)
            with torch.autocast("cuda",torch.bfloat16):
                loss=F.mse_loss(ddp(pack,noisy,steps).float(),y)
            (loss*(len(y)*8/total)).backward()
            loss_sum+=loss.detach()*len(y)
    nn.utils.clip_grad_norm_(ddp.parameters(),1,error_if_nonfinite=True)
    opt.step()
    return loss_sum


@torch.no_grad()
def assess(net,ds,ids,codec,scheduler,rank,tag):
    net.eval()
    local=np.asarray(ids)[rank::8]
    gen=torch.Generator(device="cuda").manual_seed(1042+rank)
    rows=[]
    scheduler.set_timesteps(16,device="cuda")
    for b in DataLoader(ds,batch_size=16,sampler=local,num_workers=2):
        pack=codec.encode(b,False)
        x=torch.randn(pack["action"].shape,device="cuda",generator=gen)
        with torch.autocast("cuda",torch.bfloat16):
            cond=net.condition(pack)
            for t in scheduler.timesteps:
                pred=net.denoise(x,t,cond).float()
                x=scheduler.step(pred,t,x,eta=0.).prev_sample
        mean,std=codec.stats["action"]
        rows.append((x*std+mean).cpu().numpy())
    all_rows=[None]*8 if rank==0 else None
    dist.gather_object((local,np.concatenate(rows)),all_rows,dst=0)
    if rank!=0:
        return
    ix=np.concatenate([r[0] for r in all_rows])
    order=ix.argsort()
    ix=ix[order]
    np.testing.assert_array_equal(ix,np.sort(ids))
    pred=np.concatenate([r[1] for r in all_rows])[order]
    y=ds.values["action"][ix]
    err=errors(pred,y)
    hold=errors(np.repeat(y[:,:1],16,axis=1),y)
    def metrics(mask):
        avg=err[mask].mean((0,1))
        ref=hold[mask].mean((0,1))
        return dict(mean=avg.tolist(),hold=ref.tolist(),score=float((avg/np.maximum(ref,1e-9)).mean()))
    groups=ds.groups[ix]
    result=metrics(np.ones(len(ix),bool))
    result.update(count=len(ix),by_group={str(g):metrics(groups==g) for g in sorted(set(groups))},
                  by_future_step=err.mean(0).tolist())
    selected=[np.flatnonzero(groups==g)[0] for g in sorted(set(groups))[:6]]
    np.savez_compressed(OUT/(tag+".npz"),indices=ix[selected],pred=pred[selected],target=y[selected])
    save(OUT/(tag+".json"),result)
    return result["score"]


def run(args):
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",device_id=torch.device("cuda",rank))
    assert dist.get_world_size()==8
    torch.set_num_threads(2)
    torch.manual_seed(42)
    train=Cached("train")
    codec=Codec()
    signature={k:digest(ROOT/k) for k in ("index.json","split.json","train_stats.json")}
    signature.update(architecture="dinov2_s_unet",batch=256,epochs=150,seed=42,
                     trainer=digest(Path(__file__)),model=digest(Path(__file__).with_name("newton_overfit.py")))
    state=dict(best=None,stale=0,worse=0,prev_train=None,stop=False)
    net=Model("dino","unet",sum(train.values[k][0].size for k in STATE)).cuda()
    ddp=DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    opt=torch.optim.AdamW([{"params":net.vision.parameters()},{"params":[p for n,p in net.named_parameters()
                          if not n.startswith("vision.")]}],lr=4e-4,weight_decay=.01)
    scheduler=DDIMScheduler(num_train_timesteps=50,beta_schedule="squaredcos_cap_v2",prediction_type="sample",clip_sample=False)
    start=1
    torch.manual_seed(42+rank)
    if args.resume or args.mode=="probe-reload":
        path=OUT/("probe.pt" if args.mode=="probe-reload" else "last.pt")
        ck=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        assert ck["identity"]==signature
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["optimizer"])
        state=ck["review"]
        start=ck["epoch"]+1
        restore(ck["states"][rank])
        del ck
    if args.mode.startswith("probe"):
        b=next(iter(DataLoader(train,batch_size=32,sampler=list(range(32*rank,32*rank+32)))))
        if args.mode=="probe":
            assert not torch.equal(codec.encode(b,True)["image"],codec.encode(b,False)["image"])
            mean,std=codec.stats["action"]
            torch.testing.assert_close(codec.encode(b,False)["action"]*std+mean,b["action"].cuda(),atol=2e-5,rtol=1e-5)
            fit_batch(ddp,opt,b,codec,scheduler,args.micro,1,256)
            checkpoint(OUT/"probe.pt",ddp,opt,0,state,signature,rank)
        loss=fit_batch(ddp,opt,b,codec,scheduler,args.micro,2,256)
        sample=torch.cat([p.detach().flatten()[:8].float() for p in net.parameters()])
        comparison=sample.clone()
        dist.broadcast(comparison,0)
        torch.testing.assert_close(comparison,sample)
        # Compare all ranks' next updates with the same updates after an actual process restart.
        path=OUT/f"probe-rank-{rank}.pt"
        if args.mode=="probe":
            torch.save((loss,sample),path)
        else:
            expected=torch.load(path,map_location="cuda",weights_only=True)
            torch.testing.assert_close(loss,expected[0],rtol=.003,atol=.002)
            torch.testing.assert_close(sample,expected[1],rtol=.003,atol=2e-5)
        dist.barrier()
        if rank==0: print(args.mode,"PASSED",flush=True)
        return
    val=Cached("validation")
    probe=np.sort(np.random.default_rng(42).choice(len(train),2048,replace=False))
    if rank==0: save(OUT/"config.json",dict(identity=signature,micro=args.micro,weight_decay=.01))
    for epoch in range(start,151):
        if state["stop"]: break
        ddp.train()
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(42+epoch)).numpy()
        batches=[order[i:i+256] for i in range(0,len(order),256)]
        loader=DataLoader(train,batch_sampler=[b[rank::8] for b in batches],num_workers=3,pin_memory=True,
                          prefetch_factor=2,generator=torch.Generator().manual_seed(epoch+42))
        loss_total=torch.zeros((),device="cuda")
        torch.cuda.reset_peak_memory_stats()
        then=time.monotonic()
        for j,b in enumerate(loader):
            try:
                loss_total+=fit_batch(ddp,opt,b,codec,scheduler,args.micro,epoch-1+(j+1)/len(batches),len(batches[j]))
            except Exception as exc:
                save(OUT/f"failure-rank-{rank}.json",dict(epoch=epoch,batch=j,ids=batches[j][rank::8].tolist(),error=str(exc)))
                raise
            if rank==0 and j%50==0: print("TRAIN",epoch,j,len(batches),flush=True)
        dist.all_reduce(loss_total)
        elapsed=time.monotonic()-then
        if rank==0:
            save(OUT/f"epoch-{epoch}.json",dict(epoch=epoch,loss=loss_total.item()/len(train),seconds=elapsed,
                windows_per_second=len(train)/elapsed,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,
                remaining_training_hours=(150-epoch)*elapsed/3600))
        if epoch==1 or epoch%15==0:
            formal=epoch%15==0
            v=assess(net,val,np.arange(len(val)) if formal else np.arange(256),codec,scheduler,rank,f"val-{epoch}")
            t=assess(net,train,probe if formal else probe[:256],codec,scheduler,rank,f"train-{epoch}")
            if rank==0 and formal:
                old=state["best"]
                state["stale"]=state["stale"]+1 if old is not None and v>old*.99 else 0
                worse=old is not None and v>=old*1.05 and t<state["prev_train"]
                state["worse"]=state["worse"]+1 if worse else 0
                if old is None or v<old:
                    atomic_torch(OUT/"best.pt",dict(net=net.state_dict(),epoch=epoch,identity=signature))
                    state["best"]=v
                state["prev_train"]=t
                state["stop"]=(epoch>=60 and state["stale"]>=3) or state["worse"]>=2
                save(OUT/f"review-{epoch}.json",state)
            msg=[state]
            dist.broadcast_object_list(msg,src=0)
            state=msg[0]
        checkpoint(OUT/"last.pt",ddp,opt,epoch,state,signature,rank)
    if not (OUT/"test-final.json").exists():
        ck=torch.load(OUT/"best.pt",map_location="cpu",weights_only=False,mmap=True)
        net.load_state_dict(ck["net"])
        test=Cached("test")
        assess(net,test,np.arange(len(test)),codec,scheduler,rank,"test-final")
    dist.barrier()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["probe","probe-reload","train"])
    p.add_argument("--micro",type=int,default=32,choices=[16,32])
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
    dist.destroy_process_group()
