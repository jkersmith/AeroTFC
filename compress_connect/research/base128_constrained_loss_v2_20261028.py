"""Local quantization-cell relaxation; avoids full-step noise on mostly-zero Y.

Same external-q/dual and integer-CDF cost as v1. The task input is a smooth
expectation of integer rounding, not a full-bin additive-noise feature field.
"""
import math
import torch
from compress_connect.research.base128_constrained_loss_20261028 import (
    table,integer_cost,coder_expected_bits,rate_proxy,antithetic_noise,initial_duals,update_dual)
from compress_connect.research.base128_wire_20261028 import pad_base
from compress_connect.research.instance_repair_codec_20261026 import branch_losses

REVISION='ctb6-externalq-localcell-cdfcost-20261028-v2'

def soft_round(x,tau=.1):
    if not 0<tau<=.1:raise ValueError('Cell relaxation width must be (0,.1]')
    center=x.detach().round();total=torch.zeros_like(x);mass=torch.zeros_like(x)
    for offset in range(-2,3):
        n=center+offset
        w=.5*(torch.erf((n+.5-x)/(tau*math.sqrt(2.)))-torch.erf((n-.5-x)/(tau*math.sqrt(2.))))
        total=total+w*n;mass=mass+w
    return total/mass.clamp_min(1e-12)

def objective_half(system,reference,batch,y,q,target,dual,rho,noise,sign,tau=.1,
                   quantizer='softcell',rate_kind='table'):
    pixels=batch['img'].shape[0]*batch['img'].shape[-2]*batch['img'].shape[-1]
    rate,steps=rate_proxy(system,y,q,pixels,tau)
    scaled=y/steps
    if quantizer=='softcell':
        # Antithetic jitter is <=.05 of a cell, then Gaussian rounding is local.
        value=soft_round(scaled+float(sign)*tau*noise,tau)*steps
    elif quantizer=='ste':value=(scaled+(scaled.round()-scaled).detach())*steps
    else:raise ValueError(quantizer)
    features,_=system.task_features(pad_base(value))
    det,bg,quality,_=branch_losses(system,reference,batch,[f.float() for f in features])
    task=det+.25*bg+.25*quality;violation=(rate-float(target))/float(target)
    penalty=float(dual)*violation+.5*float(rho)*violation.clamp_min(0).square()
    return task+penalty,dict(task=task,detection=det,background=bg,quality=quality,
        proxy_complete_rate=rate,relative_budget_violation=violation,rate_penalty=penalty,
        candidate_rms=y.square().mean().sqrt(),task_input_rms=value.square().mean().sqrt())
