"""Independent end-to-end CTB6 training surrogate; hard wire stays unchanged.

Task relaxation and coder-table expected cost are honest smooth objectives.
Neither is presented as the derivative of a hard, post-refitted transaction.
"""
import math
import numpy as np
import torch
from compress_connect.compression import conditional_rans as rans
from compress_connect.research.base128_wire_20261028 import pad_base
from compress_connect.research.instance_repair_codec_20261026 import branch_losses

REVISION='ctb6-externalq-antithetic-cdfcost-20261028-v1'
_COSTS={}

def table(device,dtype=torch.float32):
    key=(str(device),str(dtype))
    if key not in _COSTS:
        _,cdf,_=rans.gaussian_compact_cdf_bank(31,1)
        _COSTS[key]=torch.as_tensor(-np.log2(np.diff(cdf,axis=1)/4096.),device=device,dtype=dtype)
    return _COSTS[key]

def integer_cost(symbol,model,costs):
    symbol=symbol.long();core=symbol.abs()<=31
    idx=torch.where(core,symbol+31,torch.full_like(symbol,63))
    # Same ZigZag LEB128 byte length as the actual escape stream.
    zig=torch.where(symbol>=0,2*symbol,-2*symbol-1).clamp_min(0)
    nbytes=torch.where(zig<128,1,torch.where(zig<16384,2,3))
    return costs[model,idx]+torch.where(core,0,8*nbytes).to(costs.dtype)

def coder_expected_bits(x,relative_scale,tau=.10):
    """Gaussian-soft rounding and log-scale interpolation of integer CDF costs.

    Five nearby cells cover >1-1e-80 mass for tau<=.1. Renormalization makes
    the declared truncated distribution exact. Symbol centers are not gradients.
    """
    if not 0<tau<=.1:raise ValueError('Declared rounding width must be (0,.1]')
    if x.shape!=relative_scale.shape:relative_scale=relative_scale.expand_as(x)
    if not torch.isfinite(x).all() or x.detach().abs().max()>32700:raise FloatingPointError('Unsafe symbol range')
    t=((relative_scale.clamp(rans.SCALE_MIN,rans.SCALE_MAX).log()-math.log(rans.SCALE_MIN))*
        (rans.SCALE_LEVELS-1)/(math.log(rans.SCALE_MAX)-math.log(rans.SCALE_MIN)))
    lo=t.detach().floor().long().clamp(0,63);hi=(lo+1).clamp_max(63);mix=t-lo.to(t.dtype)
    center=x.detach().round();costs=table(x.device,x.dtype)
    total=torch.zeros_like(x);mass=torch.zeros_like(x)
    for offset in range(-2,3):
        n=center+offset
        upper=(n+.5-x)/(tau*math.sqrt(2.));lower=(n-.5-x)/(tau*math.sqrt(2.))
        weight=.5*(torch.erf(upper)-torch.erf(lower))
        c0=integer_cost(n,lo,costs);c1=integer_cost(n,hi,costs)
        total=total+weight*(c0+(c1-c0)*mix);mass=mass+weight
    return (total/mass.clamp_min(1e-12)).sum()

def rate_proxy(system,y,q,pixels,tau=.1):
    with system.entropy_model.condition('base',float(q)):
        steps=system.entropy_model.effective_quant_steps()[:,:128]*float(q)
        z=y.new_zeros(y.shape[0],128,y.shape[-2]//4,y.shape[-1]//4)
        scale,mean=system.entropy_model.decode_parameters(z,y.shape[-2:])
        # Current E21 profile is scale-only. No silent mean/lattice conversion.
        if mean[:,:128].detach().count_nonzero():raise ValueError('Scale-only profile required')
        bits=coder_expected_bits(y/steps,scale[:,:128]/steps,tau)
    return (bits+8*(76+12))/pixels,steps

def antithetic_noise(y,seed):
    gen=torch.Generator(device=y.device).manual_seed(int(seed))
    return torch.rand(y.shape,device=y.device,dtype=y.dtype,generator=gen)-.5

def objective_half(system,reference,batch,y,q,target,dual,rho,noise,sign,tau=.1,
                   quantizer='noise',rate_kind='table'):
    """One half of antithetic accumulation; caller averages both losses."""
    pixels=batch['img'].shape[0]*batch['img'].shape[-2]*batch['img'].shape[-1]
    rate,steps=rate_proxy(system,y,q,pixels,tau)
    if quantizer=='noise':value=y+float(sign)*noise*steps
    elif quantizer=='ste':
        scaled=y/steps;value=(scaled+(scaled.round()-scaled).detach())*steps
    else:raise ValueError(quantizer)
    features,_=system.task_features(pad_base(value))
    det,bg,quality,_=branch_losses(system,reference,batch,[f.float() for f in features])
    task=det+.25*bg+.25*quality
    violation=(rate-float(target))/float(target)
    penalty=float(dual)*violation+.5*float(rho)*violation.clamp_min(0).square()
    loss=task+penalty
    return loss,dict(task=task,detection=det,background=bg,quality=quality,
        proxy_complete_rate=rate,relative_budget_violation=violation,rate_penalty=penalty,
        candidate_rms=y.square().mean().sqrt(),task_input_rms=value.square().mean().sqrt())

def initial_duals(targets,legacy_weight=4.):
    return {str(float(b)):dict(value=legacy_weight*float(b),ema=0.,count=0) for b in sorted(set(targets))}

def update_dual(state,target,actual_bpp,eta=.05,beta=.9):
    row=state[str(float(target))];v=(float(actual_bpp)-target)/target
    row['ema']=beta*row['ema']+(1-beta)*v;row['count']+=1
    row['value']=max(0.,row['value']+eta*row['ema'])
