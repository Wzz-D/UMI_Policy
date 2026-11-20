"""Dual-view CLIP, fingertip histories and the upstream UMI-FT conditional U-Net."""
import hashlib
import os
from pathlib import Path
import sys

import timm
from timm.models.vision_transformer import checkpoint_filter_fn
import torch
from action_targets import MODES, transform
from torch import nn
import torch.nn.functional as F
from diffusers import DDIMScheduler

UPSTREAM = Path(os.environ.get('UMIFT_ROOT', '/root/Wzz/UMI-FT'))
sys.path.insert(0, str(UPSTREAM/'PyriteML'))
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D

WEIGHTS = Path('/root/Wzz/dp_runs/weights/vit-b32.bin')
WEIGHT_SHA = 'bd41409c7f2bb021cd96142f3a490caa78494cf4ec7f245d916bc33641a80d09'


class Normalizer(nn.Module):
    def __init__(self, stats):
        super().__init__()
        for field, pair in stats.items():
            for name, values in pair.items():
                self.register_buffer(field+'_'+name, torch.tensor(values, dtype=torch.float32))

    def encode(self, field, value):
        return (value-getattr(self, field+'_center'))/getattr(self, field+'_scale')

    def decode(self, action):
        return action*self.action_scale + self.action_center


class Policy(nn.Module):
    def __init__(self, stats, weights=None, prediction_type='epsilon', action_target='absolute'):
        super().__init__()
        if action_target not in MODES:
            raise ValueError(action_target)
        self.action_target = action_target
        self.norm = Normalizer(stats)
        self.random_crop = True
        self.vision = timm.create_model('vit_base_patch32_clip_224.openai', pretrained=False,
                                        num_classes=0, act_layer='quick_gelu')
        if weights is not None:
            with Path(weights).open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            if digest != WEIGHT_SHA:
                raise ValueError(f'Unexpected CLIP checkpoint digest: {digest}')
            state = torch.load(weights, map_location='cpu', mmap=True, weights_only=True)
            converted = checkpoint_filter_fn(state, self.vision)
            converted.pop('head.weight', None)
            converted.pop('head.bias', None)
            self.vision.load_state_dict(converted, strict=True)
        dim = 256
        self.visual_proj = nn.Linear(self.vision.num_features, dim)
        layers = []
        for inc, out in zip([1,16,32,64,128], [16,32,64,128,dim]):
            layers.extend([nn.Conv1d(inc, out, 2, stride=2), nn.SiLU()])
        self.force = nn.Sequential(*layers)
        self.token_id = nn.Parameter(torch.randn(1, 8, dim)*0.02)
        self.fusion = nn.TransformerEncoderLayer(dim, 8, dim*2, dropout=0,
                                                  batch_first=True, norm_first=True)
        self.fused = nn.Sequential(nn.LayerNorm(dim*8), nn.Linear(dim*8, dim))
        self.unet = ConditionalUnet1D(26, global_cond_dim=dim+62, diffusion_step_embed_dim=32,
                                      down_dims=[256,512,1024], kernel_size=5, n_groups=8,
                                      cond_predict_scale=True)
        self.scheduler = DDIMScheduler(num_train_timesteps=50, beta_schedule='squaredcos_cap_v2',
                                      prediction_type=prediction_type, clip_sample=True)
        self.register_buffer('rgb_mean', torch.tensor([.48145466,.4578275,.40821073]).view(1,3,1,1))
        self.register_buffer('rgb_std', torch.tensor([.26862954,.26130258,.27577711]).view(1,3,1,1))

    def pixels(self, rgb):
        b, _, h, w, _ = rgb.shape
        # Use the same crop for both times of each view. Input order is time, then side.
        rgb = rgb.permute(0,1,4,2,3)
        side_len = min(h,w)
        if self.training and self.random_crop:
            side_len = int(side_len*.95)
            x = torch.randint(w-side_len+1, (b,2)).tolist()
            y = torch.randint(h-side_len+1, (b,2)).tolist()
            crops = [rgb[i,j,:,y[i][j%2]:y[i][j%2]+side_len,x[i][j%2]:x[i][j%2]+side_len]
                     for i in range(b) for j in range(4)]
            rgb = torch.stack(crops)
        else:
            y0, x0 = (h-side_len)//2, (w-side_len)//2
            rgb = rgb[:,:,:,y0:y0+side_len,x0:x0+side_len].reshape(-1,3,side_len,side_len)
        rgb = F.interpolate(rgb.float(), (224,224), mode='bilinear', align_corners=False)/255
        return (rgb-self.rgb_mean)/self.rgb_std

    def tactile(self, hist):
        x = self.norm.encode('hist', hist.transpose(1,2)).transpose(1,2)
        return self.force(x.reshape(-1,1,32)).reshape(hist.shape[0],4,-1)

    def condition(self, batch):
        b = len(batch['rgb'])
        vision = self.visual_proj(self.vision(self.pixels(batch['rgb']))).reshape(b,4,-1)
        tokens = torch.cat([vision, self.tactile(batch['hist'])], dim=1)+self.token_id
        feature = self.fused(self.fusion(tokens).flatten(1))
        return torch.cat([feature,self.norm.encode('state',batch['state']).flatten(1)], dim=1)

    def objective(self, batch, noise=None, time=None, joint_weight=1., return_unweighted=False):
        action = self.norm.encode('action', transform(batch['action'], batch, self.action_target))
        if noise is None:
            noise = torch.randn_like(action)
        if time is None:
            time = torch.randint(50, (len(action),), device=action.device)
        noisy = self.scheduler.add_noise(action, noise, time)
        estimate = self.unet(noisy, time, global_cond=self.condition(batch))
        target = action if self.scheduler.config.prediction_type=='sample' else noise
        estimate, target = estimate.float(), target.float()
        raw = F.mse_loss(estimate, target)
        loss = raw
        if joint_weight != 1.:
            joint_indices = [9,10,22,23]
            joint = F.mse_loss(estimate[...,joint_indices], target[...,joint_indices])
            loss = (26*raw + 4*(joint_weight-1)*joint)/(22 + 4*joint_weight)
        return (loss, raw.detach()) if return_unweighted else loss

    @torch.no_grad()
    def predict(self, batch, generator):
        cond = self.condition(batch)
        x = torch.randn((len(cond),16,26), device=cond.device, generator=generator)
        self.scheduler.set_timesteps(16, device=cond.device)
        for step in self.scheduler.timesteps:
            eps = self.unet(x, step, global_cond=cond)
            x = self.scheduler.step(eps.float(), step, x).prev_sample
        return transform(self.norm.decode(x), batch, self.action_target, decode=True)
