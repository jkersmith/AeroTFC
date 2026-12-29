"""Path-aware gradient checks and exact Adam continuation for added modules."""
import hashlib
import math
import torch
from compress_connect.research.budgeted_instance_codec_20261027 import optimizer_groups


def norms(system,explicit_base=False,query=False,detail_active=True):
    groups=optimizer_groups(system)
    modules={g['name']:g['params'] for g in groups}
    modules.update({'entropy_'+n:list(getattr(system.entropy_model,n).parameters())
        for n in ['hyper_encoder','hyper_decoder','entropy_bottleneck']})
    result={}
    for name,parameters in modules.items():
        values=[p.grad for p in parameters if p.grad is not None]
        if any(not torch.isfinite(g).all() for g in values):raise FloatingPointError('Nonfinite gradient: '+name)
        value=sum(float(g.float().square().sum()) for g in values)**.5;result[name]=value
        expected=name not in ['selector','entropy_hyper_encoder','entropy_entropy_bottleneck']
        if name=='selector':expected=query
        if name in ['detail_bridge','instance_increment','shared_prior']:expected=detail_active
        if name in ['entropy_hyper_encoder','entropy_entropy_bottleneck']:expected=explicit_base
        if expected and value<=0:raise FloatingPointError('Missing active-path gradient: '+name)
    return result


def migrated_optimizer(system,old):
    groups=optimizer_groups(system)
    optimizer=torch.optim.AdamW(groups[:10],weight_decay=5e-4)
    assert [g['name'] for g in old['param_groups']]==[g['name'] for g in groups[:10]]
    assert [len(g['params']) for g in old['param_groups']]==[len(g['params']) for g in groups[:10]]
    optimizer.load_state_dict(old)
    for group in groups[10:]:optimizer.add_param_group(group)
    return optimizer


def digest(value):
    h=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):
            v=v.detach().cpu().contiguous();h.update(str((v.dtype,tuple(v.shape))).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());visit(v[k])
        elif isinstance(v,(tuple,list)):
            for x in v:visit(x)
        elif hasattr(v,'tobytes'):h.update(v.tobytes())
        else:h.update(repr(v).encode())
    visit(value);return h.hexdigest()
