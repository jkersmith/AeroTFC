"""Rectangular landmark retrieval with counterfactual task/cost supervision.

Inspired by MiTA (Wen et al., arXiv:2602.01219). This is a cross-resolution
codec adapter implemented in ordinary PyTorch, not the author's CLS-token
FlashAttention implementation. All selections are encoder-internal; the
result is quantized in the existing single 192-channel entropy latent.
"""
from __future__ import annotations

import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from compress_connect.research.detail_guided_codec_20261023 import make_detail_codec, guided_objective
from compress_connect.research.revision_adapters_20261022 import QuantizationConditionedCodec

ROOT=Path(__file__).resolve().parents[2]
WARM=ROOT/'test_result/detail_guidance_20261023/training/detail_guided_fixed/epoch_08.pth'


def stable_topk(scores,k):
    """Stable descending order: equal scores use ascending original index."""
    return torch.argsort(scores,dim=-1,descending=True,stable=True)[...,:min(k,scores.shape[-1])]


class LandmarkRetrieval(nn.Module):
    def __init__(self,channels=192,source_channels=128,hidden=32,heads=4,landmarks=4,topk=16,keep=4):
        super().__init__()
        self.hidden,self.heads,self.landmarks,self.topk,self.keep=hidden,heads,landmarks,topk,keep
        self.query=nn.Conv2d(channels,hidden,1)
        self.key_value=nn.Conv2d(source_channels,2*hidden,1)
        self.qnorm=nn.LayerNorm(hidden);self.knorm=nn.LayerNorm(hidden)
        self.qcondition=nn.Linear(1,2*hidden)
        self.project=nn.Conv2d(hidden,channels,1)
        self.selector=nn.Sequential(nn.Conv2d(hidden+1,32,1),nn.GELU(),nn.Conv2d(32,2,1))
        # A modest nonzero residual permits measurable hard-quantized probes early.
        nn.init.normal_(self.project.weight,std=1e-2);nn.init.zeros_(self.project.bias)
        nn.init.normal_(self.qcondition.weight,std=1e-3);nn.init.zeros_(self.qcondition.bias)
        nn.init.normal_(self.selector[-1].weight,std=1e-3);nn.init.zeros_(self.selector[-1].bias)
        with torch.no_grad():self.selector[-1].bias[0]=.02

    def forward(self,main,source,q,variant='task'):
        b,_,h,w=main.shape;d=self.hidden//self.heads
        query=self.query(main)
        condition=query.new_full((b,1),math.log2(float(q)))
        scale,bias=self.qcondition(condition).chunk(2,1)
        query=query*(1+.1*scale.tanh()[:,:,None,None])+.1*bias.tanh()[:,:,None,None]
        qt=self.qnorm(query.flatten(2).transpose(1,2)).transpose(1,2)
        km,vm=self.key_value(source).chunk(2,1)
        kt=self.knorm(km.flatten(2).transpose(1,2)).transpose(1,2)
        vt=vm.flatten(2)
        grid=(min(self.landmarks,h),min(self.landmarks,w))
        landmarks=F.adaptive_avg_pool2d(qt.reshape(b,self.hidden,h,w),grid).flatten(2)
        def split(x):return x.reshape(b,self.heads,d,-1).transpose(-2,-1)
        qs,ks,vs,ls=map(split,[qt,kt,vt,landmarks])
        # At most 16 landmarks inspect the H/4 source. Every output remains H/16.
        score=torch.matmul(ls.float(),ks.float().transpose(-2,-1))/math.sqrt(d)
        landmark_values=torch.matmul(score.softmax(-1).to(vs.dtype),vs)
        shared_score=torch.matmul(qs.float(),ls.float().transpose(-2,-1))/math.sqrt(d)
        shared=torch.matmul(shared_score.softmax(-1).to(vs.dtype),landmark_values)
        if variant=='summary':
            fine=torch.zeros_like(shared)
            expert_indices=None
        else:
            # Route on the unpooled H/16 query grid; select raw H/4 key/value entries.
            expert_indices=stable_topk(score,self.topk)
            nq=qs.shape[-2];nk=expert_indices.shape[-1]
            bb=torch.arange(b,device=main.device)[:,None,None,None]
            hh=torch.arange(self.heads,device=main.device)[None,:,None,None]
            expert_keys=ks[bb,hh,expert_indices]
            expert_values=vs[bb,hh,expert_indices]
            routing=stable_topk(shared_score,1).squeeze(-1)
            bi=torch.arange(b,device=main.device)[:,None,None]
            hi=torch.arange(self.heads,device=main.device)[None,:,None]
            picked_k=expert_keys[bi,hi,routing]
            picked_v=expert_values[bi,hi,routing]
            detail_score=(qs.float().unsqueeze(-2)*picked_k.float()).sum(-1)/math.sqrt(d)
            # One softmax over shared and selected details, matching MiTA's mixture principle.
            weights=torch.cat((shared_score,detail_score),-1).softmax(-1)
            ns=shared_score.shape[-1]
            mixed=torch.matmul(weights[...,:ns].to(vs.dtype),landmark_values)
            mixed=mixed+(weights[...,ns:].to(vs.dtype).unsqueeze(-1)*picked_v).sum(-2)
            fine=mixed-shared
        def image(x):return x.transpose(-2,-1).reshape(b,self.hidden,h,w)
        shared_delta=.2*self.project(image(shared))
        # Subtract projection bias: an absent fine feature must contribute exactly zero.
        fine_delta=.2*F.conv2d(image(fine),self.project.weight,None)
        qplane=query.new_full((b,1,h,w),math.log2(float(q)))
        # Auxiliary gains must not change the common features via their regression loss.
        predicted=F.adaptive_avg_pool2d(self.selector(torch.cat((query.detach(),qplane),1)),grid)
        gain=predicted[:,0].flatten(1)
        cost=F.softplus(predicted[:,1].flatten(1))+.001  # Units of 256 estimated bits.
        if variant=='task':rank=gain/cost
        else:rank=F.adaptive_avg_pool2d(image(fine).float().square().mean(1,keepdim=True),grid).flatten(1)
        count=min(self.keep,rank.shape[-1]);indices=stable_topk(rank,count)
        hard=torch.zeros_like(rank).scatter_(1,indices,1.)
        if variant=='summary':hard.zero_()
        # Hard, capped deployment selection; smooth straight-through routing in training.
        threshold=rank.gather(1,indices[:,-1:]).detach()
        soft=torch.sigmoid((rank-threshold)/.1)
        gate=hard+(soft-soft.detach()) if self.training and variant in {'task','routed'} else hard
        mask=F.interpolate(gate.reshape(b,1,*grid),size=(h,w),mode='nearest')
        output=main+shared_delta+mask*fine_delta
        cache=dict(main=main,y=output,fine_delta=fine_delta,group_mask=hard,group_grid=grid,
                   predicted_gain=gain,predicted_cost=cost,selected_groups=indices,
                   expert_indices=expert_indices,source_shape=source.shape[-2:],query_shape=(h,w))
        return output,cache


class RoutedEncoder(nn.Module):
    def __init__(self,old,variant):
        super().__init__()
        self.shared,self.base_head,self.blocks=old.shared,old.base_head,old.blocks
        self.retrieval=LandmarkRetrieval();self.variant=variant;self.active_q=3.;self.cache={}

    def forward(self,x,task_guidance_h8=None,compute_aux=True):
        source=None
        for i,layer in enumerate(self.shared):
            x=layer(x)
            if i%2:x=self.blocks[i//2](x)
            if i==3:source=x
        main=self.base_head(x)
        y,self.cache=self.retrieval(main,source,self.active_q,self.variant)
        return y,None,None


class BudgetedCodec(QuantizationConditionedCodec):
    def encode_latent(self,*args,**kwargs):
        config=kwargs.get('qconfig')
        if config is not None:self.adaptive_encoder.active_q=float(config.cold_quant_step)
        return super().encode_latent(*args,**kwargs)


def make_budgeted_codec(structure='task',device='cpu',checkpoint=None,seed=42):
    if structure not in {'summary','routed','task'}:raise ValueError(structure)
    model,config=make_detail_codec('detail',device='cpu',checkpoint=WARM,seed=seed)
    model.adaptive_encoder=RoutedEncoder(model.adaptive_encoder,structure)
    model.__class__=BudgetedCodec
    model.joint_structure='resctx'
    model.adaptive_encoder.requires_grad_(True)
    model.router_structure=structure;config['router_structure']=structure
    if checkpoint is not None:
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['structure']!=structure:raise ValueError('Router checkpoint mismatch')
        model.load_state_dict(state['codec_state'],strict=True)
    return model.to(device),config


def hard_latent(codec,y,q):
    """Hard-quantized reconstruction and likelihood bits; training-only cost proxy."""
    entropy=codec.entropy_model
    if codec.latent_gain_log is not None:y=y*codec.effective_latent_gain()
    was_training=entropy.training;entropy.eval()
    try:
        z=entropy.hyper_analysis(y)
        zh,zp=entropy.entropy_bottleneck(z,ste_reconstruction=True,quant_steps=entropy.z_quant_steps())
        zh=zh.clamp(-128,127)
        scales,means=entropy.decode_parameters(zh,y.shape[-2:])
        yh,yp=entropy.gaussian_conditional(y,scales,means,quant_steps=entropy.effective_quant_steps()*q,ste_reconstruction=True)
        bits=-(yp.clamp_min(1e-9).log2().sum()+zp.clamp_min(1e-9).log2().sum())
        codec.adaptive_decoder.active_q=float(q)
        return codec.decode_latent(yh).clamp(0,1),bits
    finally:entropy.train(was_training)


def counterfactual_latent(cache,group):
    grid=cache['group_grid'];b=cache['y'].shape[0]
    indicator=torch.zeros_like(cache['group_mask']);indicator[:,group]=1.
    mask=F.interpolate(indicator.reshape(b,1,*grid),cache['y'].shape[-2:],mode='nearest')
    included=cache['group_mask'][:,group].bool()
    sign=torch.where(included,-1.,1.).reshape(b,1,1,1)
    return cache['y'].detach()+sign*mask*cache['fine_delta'].detach(),included


def budgeted_objective(codec,receiver,reference,batch,q,*,joint=False,rate_weight=.2,probe=0):
    codec.adaptive_encoder.active_q=float(q)
    # Retain the tested GT/instance/multiscale objective; replace its fixed rate coefficient.
    loss,parts=guided_objective(codec,receiver,reference,batch,q,guided=True,joint=joint)
    loss=loss+(rate_weight-.05)*parts['rate']
    zero=loss*0
    gain_loss,cost_loss,observed_gain,observed_bits,baseline_gap=zero,zero,zero,zero,zero
    cache=codec.adaptive_encoder.cache
    if codec.router_structure=='task':
        if batch['img'].shape[0]!=1:raise ValueError('Counterfactual targets currently require batch=1')
        group=int(probe)%cache['group_mask'].shape[-1]
        counterfactual,included=counterfactual_latent(cache,group)
        with torch.no_grad():
            # Paired deterministic entropy estimates, never reported as actual packet bytes.
            full_image,full_bits=hard_latent(codec,cache['y'].detach(),q)
            cf_image,cf_bits=hard_latent(codec,counterfactual,q)
            full_batch=dict(batch,img=full_image)
            full_loss=receiver.loss(full_batch,preds=receiver(full_image))[0].sum()
            cf_batch=dict(batch,img=cf_image)
            cf_loss=receiver.loss(cf_batch,preds=receiver(cf_image))[0].sum()
            direction=1. if bool(included[0]) else -1.
            observed_gain=direction*(cf_loss-full_loss)
            observed_bits=direction*(full_bits-cf_bits)
            baseline_gap=full_loss-parts['detection_compressed'].detach()
            gain_target=observed_gain.clamp(-2,2)
            cost_target=(observed_bits/256).clamp(.001,100)
        gain_loss=F.smooth_l1_loss(cache['predicted_gain'][0,group],gain_target,beta=.05)
        cost_loss=F.smooth_l1_loss(cache['predicted_cost'][0,group],cost_target,beta=.1)
        loss=loss+.05*gain_loss+.01*cost_loss
    parts.update(gain_regression=gain_loss,cost_regression=cost_loss,observed_task_gain=observed_gain,
                 observed_marginal_bits=observed_bits,counterfactual_baseline_gap=baseline_gap,
                 selected_groups=cache['group_mask'].sum(1).mean(),
                 rate_weight=loss.new_tensor(rate_weight))
    return loss,parts
