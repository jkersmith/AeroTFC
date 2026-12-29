"""Controlled task adapters on one immutable codec base for the paper revision.

The SFMA class is loaded verbatim from the locally archived author source.
This is a common-base module comparison, not a reproduction of the full TIC
architecture or its published dataset/score.
"""
from __future__ import annotations
import ast
import copy
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from compress_connect.inference import load_model
from compress_connect.models.saliency_net import SaliencyNet
from compress_connect.models.compression_model import CompressionModel
from compress_connect.models.task_aware_hyperprior_codec import (
    TaskAwareHyperpriorEncoder, TaskAwareHyperpriorDecoder,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'test_result/v22_module_ablation_20261002/hybrids/rollback_encoder.pth'
TEACHER = ROOT / 'checkpoints/teachers/task_teacher_v10_fourclass_equivalent_20260914.pt'
AUTHOR = ROOT / 'third_party/adapt_icmh_author_20261022/ECCV2024-AdpatICMH-main/examples/models/tic_sfma.py'
PYRAMID = ('pyramid','pyrsingle','pyrunbounded','pyrnoq')
VARIANTS = ('base', 'plain', 'sfma', 'dual', 'single', 'unbounded')+PYRAMID


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def author_sfma():
    tree = ast.parse(AUTHOR.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SFMA')
    namespace = dict(torch=torch, nn=nn)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(AUTHOR), 'exec'), namespace)
    return namespace['SFMA']


class MatchedSingleMap(SaliencyNet):
    """Same parameters as dual: both outputs learn S, then average, without P*I."""
    def forward_components(self, x):
        body = self._saliency_body(self._extract_shared_features(x))
        a = self.saliency_out(body)
        b = self.presence_out(self.presence_conv(body))
        return dict(saliency=(a+b)*.5, importance=a, presence=b)


class ConstantMap(nn.Module):
    head_type = 'dual'

    def forward_components(self, x):
        ones = torch.ones(x.shape[0], 1, x.shape[-2]//8, x.shape[-1]//8, device=x.device, dtype=x.dtype)
        return dict(saliency=ones, importance=ones, presence=ones)

    def forward(self, x):
        return self.forward_components(x)['saliency']


class RevisionEncoder(TaskAwareHyperpriorEncoder):
    def __init__(self, variant):
        super().__init__(gdn_parameterization='square', task_hidden_channels=46 if variant == 'plain' else 32)
        self.variant = variant
        self.intervention = 'normal'
        self.enabled = variant != 'base'
        if variant == 'sfma':
            sfma = author_sfma()
            self.sfma = nn.ModuleList(sfma(128, 22) for _ in range(3))
            for module in self.sfma:
                nn.init.zeros_(module.s_up.weight); nn.init.zeros_(module.s_up.bias)
                nn.init.zeros_(module.f_up.weight); nn.init.zeros_(module.f_up.bias)

    def forward(self, x, task_guidance_h8=None, compute_aux=True):
        if self.variant == 'sfma' and self.enabled:
            f = x
            for i, layer in enumerate(self.shared):
                f = layer(f)
                if i % 2:
                    # The archived FFT implementation requires FP32 on this
                    # runtime; retain its author code and mathematical path.
                    with torch.autocast(device_type=f.device.type,enabled=False):
                        f = self.sfma[i//2](f.float())
            return self.base_head(f), None, None
        f = self.shared(x)
        if not self.enabled:
            return self.base_head(f), None, None
        if self.variant == 'plain':
            g = torch.ones_like(f[:, :1])
        else:
            g = F.interpolate(task_guidance_h8, f.shape[-2:], mode='bilinear', align_corners=False)
            if self.intervention == 'constant':
                g = g.mean((-2, -1), keepdim=True).expand_as(g)
            elif self.intervention == 'shuffle':
                # Fixed spatial permutation; values, per-view mean and histogram are preserved.
                n = g.shape[-2]*g.shape[-1]
                order = torch.randperm(n, generator=torch.Generator().manual_seed(20261022)).to(g.device)
                g = g.flatten(2)[:, :, order].reshape_as(g)
            g = self.guidance_floor + (1-self.guidance_floor)*g.clamp(0, 1)
        u, v = self.task_modulator(torch.cat((self.task_bottleneck(f), g), 1)).chunk(2, 1)
        if self.variant not in ('plain', 'unbounded'):
            u, v = u.tanh(), v.tanh()
        return self.base_head(f*(1+self.modulation_limit*g*u)+self.modulation_limit*g*v), None, None


class RevisionDecoder(TaskAwareHyperpriorDecoder):
    def __init__(self, variant):
        super().__init__(gdn_parameterization='square', task_hidden_channels=46 if variant == 'plain' else 32)
        self.variant = variant
        self.enabled = variant != 'base'
        if variant == 'sfma':
            sfma = author_sfma()
            self.sfma = nn.ModuleList(sfma(128, 22) for _ in range(3))
            for module in self.sfma:
                nn.init.zeros_(module.s_up.weight); nn.init.zeros_(module.s_up.bias)
                nn.init.zeros_(module.f_up.weight); nn.init.zeros_(module.f_up.bias)

    def forward(self, y):
        if not self.enabled:
            return self.base_synthesis(y)
        if self.variant == 'sfma':
            f = y
            for i, layer in enumerate(self.base_synthesis):
                f = layer(f)
                if i in (1, 3, 5):
                    with torch.autocast(device_type=f.device.type,enabled=False):
                        f = self.sfma[i//2](f.float())
            return f
        u, v = self.task_latent_refiner(self.task_latent_stem(y)).chunk(2, 1)
        if self.variant not in ('plain', 'unbounded'):
            u, v = u.tanh(), v.tanh()
        return self.base_synthesis(y*(1+self.refinement_limit*u)+self.refinement_limit*v)


def local_affine(input_channels, hidden, output_channels):
    block=nn.Sequential(nn.Conv2d(input_channels,hidden,1),nn.GELU(),
        nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden),nn.GELU(),
        nn.Conv2d(hidden,2*output_channels,1))
    nn.init.zeros_(block[-1].weight);nn.init.zeros_(block[-1].bias)
    return block


class PyramidEncoder(nn.Module):
    def __init__(self,variant):
        super().__init__()
        reference=TaskAwareHyperpriorEncoder(gdn_parameterization='square')
        self.shared,self.base_head=reference.shared,reference.base_head
        self.adapters=nn.ModuleList(local_affine(129,15,128) for _ in range(3))
        self.variant,self.enabled,self.intervention=variant,True,'normal'
        self.modulation_limit=.35

    def forward(self,x,task_guidance_h8=None,compute_aux=True):
        g=task_guidance_h8
        if self.intervention=='constant':g=g.mean((-2,-1),keepdim=True).expand_as(g)
        elif self.intervention=='shuffle':
            n=g.shape[-2]*g.shape[-1]
            order=torch.randperm(n,generator=torch.Generator().manual_seed(20261022)).to(g.device)
            g=g.flatten(2)[:,:,order].reshape_as(g)
        f=x
        for i,layer in enumerate(self.shared):
            f=layer(f)
            if i%2 and self.enabled:
                gate=.05+.95*F.interpolate(g,f.shape[-2:],mode='bilinear',align_corners=False)
                u,v=self.adapters[i//2](torch.cat((f,gate),1)).chunk(2,1)
                if self.variant!='pyrunbounded':u,v=u.tanh(),v.tanh()
                f=f*(1+self.modulation_limit*gate*u)+self.modulation_limit*gate*v
        return self.base_head(f),None,None


class PyramidDecoder(nn.Module):
    def __init__(self,variant):
        super().__init__()
        reference=TaskAwareHyperpriorDecoder(gdn_parameterization='square')
        self.base_synthesis=reference.base_synthesis
        self.context=nn.Sequential(nn.Conv2d(193,16,1),nn.GELU(),
            nn.Conv2d(16,16,3,padding=1,groups=16),nn.GELU(),nn.Conv2d(16,16,1))
        self.support_head=nn.Conv2d(16,1,1)
        self.adapters=nn.ModuleList(local_affine(145,26,128) for _ in range(3))
        self.variant,self.enabled,self.support_enabled=variant,True,True
        self.active_q=1.;self.refinement_limit=.20;self.last_presence=None

    def forward(self,y):
        if not self.enabled:return self.base_synthesis(y)
        import math
        value=0. if self.variant=='pyrnoq' else math.log2(self.active_q)
        qmap=y.new_full((y.shape[0],1,*y.shape[-2:]),value)
        context=self.context(torch.cat((y,qmap),1))
        presence=self.support_head(context).sigmoid()
        self.last_presence=presence
        f=y
        for i,layer in enumerate(self.base_synthesis):
            f=layer(f)
            if i in (1,3,5):
                ctx=F.interpolate(context,f.shape[-2:],mode='bilinear',align_corners=False)
                support=F.interpolate(presence,f.shape[-2:],mode='bilinear',align_corners=False)
                gate=.05+.95*support if self.support_enabled else torch.ones_like(support)
                local_q=f.new_full((f.shape[0],1,*f.shape[-2:]),value)
                u,v=self.adapters[i//2](torch.cat((f,ctx,local_q),1)).chunk(2,1)
                if self.variant!='pyrunbounded':u,v=u.tanh(),v.tanh()
                f=f*(1+self.refinement_limit*gate*u)+self.refinement_limit*gate*v
        return f


class QuantizationConditionedCodec(CompressionModel):
    """Pass the received packet's q to the receiver, preserving the old API."""
    def decode_latent(self,y_hat,qconfig=None):
        if qconfig is not None:self.adaptive_decoder.active_q=float(qconfig.cold_quant_step)
        return super().decode_latent(y_hat,qconfig=qconfig)


def make_model(variant, seed=42, device='cuda', checkpoint=None):
    assert variant in VARIANTS
    torch.manual_seed(seed)
    package = torch.load(BASE, map_location='cpu', weights_only=False)
    config = copy.deepcopy(package['config'])
    config.setdefault('inference', {})['container_format'] = 'compact-uniform-v1'
    config.setdefault('performance', {}).update(use_amp=False, encode_batch_size=1, decode_batch_size=1)
    model = load_model(str(BASE), config, device='cpu')
    if variant in PYRAMID:
        encoder,decoder=PyramidEncoder(variant),PyramidDecoder(variant)
        model.__class__=QuantizationConditionedCodec
    else:encoder, decoder = RevisionEncoder(variant), RevisionDecoder(variant)
    encoder.shared.load_state_dict(model.adaptive_encoder.shared.state_dict())
    encoder.base_head.load_state_dict(model.adaptive_encoder.base_head.state_dict())
    decoder.base_synthesis.load_state_dict(model.adaptive_decoder.base_synthesis.state_dict())
    model.adaptive_encoder, model.adaptive_decoder = encoder, decoder
    student_cls = MatchedSingleMap if variant in ('single','pyrsingle') else SaliencyNet
    model.saliency_net = student_cls(base_channels=32, norm_type='group', head_type='dual')
    if variant in ('base', 'plain', 'sfma'):
        model.saliency_net = ConstantMap()
    model.requires_grad_(False)
    train_modules = []
    if variant in PYRAMID:
        train_modules=[encoder.adapters,decoder.context,decoder.support_head,decoder.adapters,model.saliency_net]
    elif variant == 'sfma':
        train_modules = [encoder.sfma, decoder.sfma]
    elif variant != 'base':
        train_modules = [encoder.task_bottleneck, encoder.task_modulator,
                         decoder.task_latent_stem, decoder.task_latent_refiner]
        if variant != 'plain':
            train_modules.append(model.saliency_net)
    for module in train_modules:
        module.requires_grad_(True)
    # Do not evaluate an unused random student in constant/base/SFMA arms.
    model.revision_variant = variant
    if checkpoint:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert state['variant'] == variant and state['base_sha256'] == sha(BASE)
        model.load_state_dict(state['model_state_dict'], strict=True)
    model.to(device)
    return model, config


def guidance(model, x):
    if model.revision_variant in ('base', 'plain', 'sfma'):
        return torch.ones(x.shape[0], 1, x.shape[-2]//8, x.shape[-1]//8, device=x.device)
    return None


def training_forward(model, x, q, clip_z=False):
    """Deployment round values with STE; likelihood rate is training-only."""
    encoded = model.encode_latent(x, external_saliency=guidance(model, x), compute_hyper=False)
    y = encoded['y']
    entropy = model.entropy_model
    z = entropy.hyper_analysis(y)
    zhat, zl = entropy.entropy_bottleneck(z, ste_reconstruction=True, quant_steps=entropy.z_quant_steps())
    if clip_z:
        zhat=zhat+(zhat.clamp(-128,127)-zhat).detach()
    scales, means = entropy.decode_parameters(zhat, y.shape[-2:])
    steps = entropy.effective_quant_steps()*q
    yhat, yl = entropy.gaussian_conditional(y, scales, means, quant_steps=steps, ste_reconstruction=True)
    if model.revision_variant in PYRAMID:model.adaptive_decoder.active_q=q
    xhat = model.decode_latent(yhat)
    rate = -(yl.clamp_min(1e-9).log2().sum()+zl.clamp_min(1e-9).log2().sum())/(x.shape[0]*x.shape[-2]*x.shape[-1])
    return xhat, rate


def parameter_audit(model):
    params = dict(model.named_parameters())
    note='All common analysis/synthesis/hyperprior weights frozen; zero-output adapter initialization. Ordinary adapter hidden46, original dual hidden32+student, SFMA middle_dim22 at six GDN stages; original matched budgets differ by under2 percent.'
    if model.revision_variant in PYRAMID:
        note='Three guided analysis stages hidden15; received context16 and support head; three synthesis adapters hidden26 conditioned on context and log2(q). Total93543 trainable, within2 percent of plain92045 and SFMA94200.'
    return dict(total_parameters=sum(p.numel() for p in params.values()),
                trainable_parameters=sum(p.numel() for p in params.values() if p.requires_grad),
                trainable_names=[k for k, p in params.items() if p.requires_grad],
                note=note)
