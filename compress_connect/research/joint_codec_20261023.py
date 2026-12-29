"""Task codec candidate with residual local/global context and packet-q conditioning.

Uses the existing quantizer, hyperprior, rANS and full-file protocol. These
blocks are an experimental combination of established operations, not a
claim that residual/context attention or joint task training is new.
"""
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from compress_connect.research.revision_adapters_20261022 import make_model,QuantizationConditionedCodec

ROOT=Path(__file__).resolve().parents[2]
WARM=ROOT/'test_result/major_revision_20261022/training/full_v2/base_s42/epoch_08.pth'


class ResidualContext(nn.Module):
    def __init__(self,channels=128,hidden=32,conditioned=False):
        super().__init__()
        self.reduce=nn.Conv2d(channels,hidden,1)
        self.local3=nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden)
        self.local5=nn.Conv2d(hidden,hidden,5,padding=2,groups=hidden)
        self.attention=nn.MultiheadAttention(hidden,4,batch_first=True)
        self.norm=nn.LayerNorm(hidden)
        self.condition=nn.Linear(1,2*hidden) if conditioned else None
        self.project=nn.Conv2d(2*hidden,channels,1)
        # Small nonzero output keeps all context paths differentiable at step one.
        nn.init.normal_(self.project.weight,std=1e-3);nn.init.zeros_(self.project.bias)
        if self.condition is not None:
            nn.init.normal_(self.condition.weight,std=1e-3);nn.init.zeros_(self.condition.bias)
        self.global_enabled=True

    def forward(self,x,q=1.):
        h=F.gelu(self.reduce(x))
        local=F.gelu(self.local3(h)+self.local5(h))
        if self.global_enabled:
            grid=(min(8,h.shape[-2]),min(8,h.shape[-1]))
            tokens=F.adaptive_avg_pool2d(h,grid).flatten(2).transpose(1,2)
            tokens=self.norm(tokens)
            global_tokens=self.attention(tokens,tokens,tokens,need_weights=False)[0]
            context=global_tokens.transpose(1,2).reshape(h.shape[0],h.shape[1],*grid)
            context=F.interpolate(context,h.shape[-2:],mode='bilinear',align_corners=False)
        else:context=torch.zeros_like(h)
        if self.condition is not None:
            value=h.new_full((h.shape[0],1),math.log2(float(q)))
            scale,bias=self.condition(value).chunk(2,1)
            context=context*(1+.2*scale.tanh()[:,:,None,None])+.2*bias.tanh()[:,:,None,None]
        return x+.2*self.project(torch.cat((local,context),1))


class ContextEncoder(nn.Module):
    def __init__(self,old):
        super().__init__();self.shared=old.shared;self.base_head=old.base_head
        self.blocks=nn.ModuleList(ResidualContext() for _ in range(3))

    def forward(self,x,task_guidance_h8=None,compute_aux=True):
        for i,layer in enumerate(self.shared):
            x=layer(x)
            if i%2:x=self.blocks[i//2](x)
        return self.base_head(x),None,None


class ContextDecoder(nn.Module):
    def __init__(self,old):
        super().__init__();self.base_synthesis=old.base_synthesis
        self.blocks=nn.ModuleList(ResidualContext(conditioned=True) for _ in range(3))
        self.active_q=1.

    def forward(self,y):
        for i,layer in enumerate(self.base_synthesis):
            y=layer(y)
            if i in (1,3,5):y=self.blocks[i//2](y,self.active_q)
        return y


def make_joint_codec(structure='resctx',device='cpu',checkpoint=None,seed=42):
    assert structure in ('base','resctx','sfma')
    if structure=='sfma':
        model,config=make_model('sfma',seed=seed,device='cpu')
        model.load_state_dict(torch.load(WARM,map_location='cpu',weights_only=False)['model_state_dict'],strict=False)
    else:model,config=make_model('base',seed=seed,device='cpu',checkpoint=WARM)
    if structure=='resctx':
        model.adaptive_encoder=ContextEncoder(model.adaptive_encoder)
        model.adaptive_decoder=ContextDecoder(model.adaptive_decoder)
        model.__class__=QuantizationConditionedCodec
    model.requires_grad_(False)
    for module in [model.adaptive_encoder.shared,model.adaptive_encoder.base_head,
                   model.adaptive_decoder.base_synthesis,model.entropy_model]:module.requires_grad_(True)
    if structure=='resctx':
        model.adaptive_encoder.blocks.requires_grad_(True);model.adaptive_decoder.blocks.requires_grad_(True)
    elif structure=='sfma':
        model.adaptive_encoder.sfma.requires_grad_(True);model.adaptive_decoder.sfma.requires_grad_(True)
    model.joint_structure=structure
    config['joint_structure']=structure
    if checkpoint:
        package=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert package['structure']==structure
        model.load_state_dict(package['codec_state'],strict=True)
    return model.to(device),config


def differentiable_codec(model,x,q):
    encoded=model.encode_latent(x,external_saliency=torch.ones_like(x[:,:1,::8,::8]),compute_hyper=False)
    y=encoded['y'];entropy=model.entropy_model
    z=entropy.hyper_analysis(y)
    zhat,zl=entropy.entropy_bottleneck(z,ste_reconstruction=True,quant_steps=entropy.z_quant_steps())
    zhat=zhat+(zhat.clamp(-128,127)-zhat).detach()
    scales,means=entropy.decode_parameters(zhat,y.shape[-2:])
    yhat,yl=entropy.gaussian_conditional(y,scales,means,quant_steps=entropy.effective_quant_steps()*q,ste_reconstruction=True)
    if model.joint_structure=='resctx':model.adaptive_decoder.active_q=float(q)
    rec=model.decode_latent(yhat)
    rate=-(yl.clamp_min(1e-9).log2().sum()+zl.clamp_min(1e-9).log2().sum())/(x.shape[0]*x.shape[-2]*x.shape[-1])
    return rec,rate


def detection_objective(codec,detector,batch,q,joint=True,raw_weight=.5,rate_weight=.05):
    """GT detection gradients reach the codec; raw supervision anchors the receiver."""
    image=batch['img'];rec,rate=differentiable_codec(codec,image,q)
    compressed=dict(batch,img=rec.clamp(0,1))
    rec_loss,rec_items=detector.loss(compressed)
    rec_loss=rec_loss.sum()
    raw_loss=rec_loss.new_zeros(())
    if joint:raw_loss=detector.loss(batch)[0].sum()
    mse=F.mse_loss(rec.float(),image.float())
    total=rec_loss+raw_weight*raw_loss+rate_weight*rate+10*mse
    return total,dict(detection_compressed=rec_loss,detection_raw=raw_loss,rate=rate,
                     pixel_mse=mse,box=rec_items[0],classification=rec_items[1],dfl=rec_items[2])
