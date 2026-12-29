"""Approximately 2x-capacity prototypes: residual control and channel partition.

The partitioned candidate reserves 64 of the existing 192 entropy channels
for H/4 detail. No tiny residual gain precedes that channel assignment.
This module does not change the active 20261024 study or claim an AP gain.
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from compress_connect.models.task_hyperprior_codec import GDN,_analysis_conv,_synthesis_conv
from compress_connect.research.joint_codec_20261023 import ResidualContext,ContextDecoder
from compress_connect.research.budgeted_mita_20261024 import LandmarkRetrieval,make_budgeted_codec,stable_topk


def copy_compatible_prefix(target,source):
    """Use compatible pretrained transform blocks as initialization, never freeze."""
    current=target.state_dict();previous=source.state_dict()
    with torch.no_grad():
        for name,value in current.items():
            old=previous.get(name)
            if old is None or old.ndim!=value.ndim:continue
            if old.shape==value.shape:value.copy_(old)
            elif value.ndim in {1,2,4}:
                slices=tuple(slice(0,min(a,b)) for a,b in zip(value.shape,old.shape))
                value[slices].copy_(old[slices])
    target.load_state_dict(current)


class CapacityEncoder(nn.Module):
    def __init__(self,old,kind,n=192,hidden=64):
        super().__init__();self.kind=kind;self.active_q=4.5;self.cache={}
        self.shared=nn.Sequential(_analysis_conv(3,n),GDN(n,parameterization='square'),
            _analysis_conv(n,n),GDN(n,parameterization='square'),
            _analysis_conv(n,n),GDN(n,parameterization='square'))
        self.blocks=nn.ModuleList(ResidualContext(n,hidden) for _ in range(3))
        self.base_head=_analysis_conv(n,128 if kind=='partitioned' else 192)
        copy_compatible_prefix(self.shared,old.shared)
        copy_compatible_prefix(self.base_head,old.base_head)
        if kind=='partitioned':
            self.detail_reduce=nn.Conv2d(n,32,1)
            self.detail_project=nn.Conv2d(32*16,64,1)
            # All candidates are generated first; the outer gate imposes four groups.
            self.retrieval=LandmarkRetrieval(64,n,hidden,keep=16)
        else:self.retrieval=LandmarkRetrieval(192,n,hidden,keep=4)

    def forward(self,x,task_guidance_h8=None,compute_aux=True):
        source=None
        for i,layer in enumerate(self.shared):
            x=layer(x)
            if i%2:x=self.blocks[i//2](x)
            if i==3:source=x
        base=self.base_head(x)
        if self.kind=='residual':
            y,self.cache=self.retrieval(base,source,self.active_q,'task')
            return y,None,None
        detail=F.gelu(self.detail_reduce(source))
        ph,pw=(-detail.shape[-2])%4,(-detail.shape[-1])%4
        if ph or pw:detail=F.pad(detail,(0,pw,0,ph),mode='replicate')
        detail=self.detail_project(F.pixel_unshuffle(detail,4))
        if detail.shape[-2:]!=base.shape[-2:]:raise ValueError('Base/detail grid mismatch')
        # This flag only disables the inner straight-through gate. LayerNorm and
        # convolutions have no train/eval-specific behavior and retain gradients.
        previous_training=self.retrieval.training;self.retrieval.training=False
        try:candidate,cache=self.retrieval(detail,source,self.active_q,'task')
        finally:self.retrieval.training=previous_training
        rank=cache['predicted_gain']/cache['predicted_cost']
        ids=stable_topk(rank,min(4,rank.shape[-1]))
        hard=torch.zeros_like(rank).scatter_(1,ids,1.)
        threshold=rank.gather(1,ids[:,-1:]).detach()
        soft=torch.sigmoid((rank-threshold)/.1)
        gate=hard+(soft-soft.detach()) if self.training else hard
        b,_,h,w=base.shape
        mask=F.interpolate(gate.reshape(b,1,*cache['group_grid']),(h,w),mode='nearest')
        y=torch.cat((base,mask*candidate),1)
        # Counterfactual probes now add/remove complete reserved detail channels.
        cache.update(main=torch.cat((base,torch.zeros_like(candidate)),1),y=y,
            fine_delta=torch.cat((torch.zeros_like(base),candidate),1),
            group_mask=hard,selected_groups=ids,base_channels=128,detail_channels=64)
        self.cache=cache
        return y,None,None


class PartitionFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=nn.Conv2d(128,128,1)
        self.detail=nn.Sequential(nn.Conv2d(64,128,3,padding=1),nn.GELU())
        self.merge=nn.Conv2d(256,192,1)

    def forward(self,y):
        return self.merge(torch.cat((self.base(y[:,:128]),self.detail(y[:,128:])),1))


class CapacityDecoder(ContextDecoder):
    def __init__(self,old,kind,n=256,hidden=64):
        nn.Module.__init__(self);self.active_q=4.5
        self.input_fusion=PartitionFusion() if kind=='partitioned' else nn.Identity()
        self.base_synthesis=nn.Sequential(_synthesis_conv(192,n),GDN(n,inverse=True,parameterization='square'),
            _synthesis_conv(n,n),GDN(n,inverse=True,parameterization='square'),
            _synthesis_conv(n,n),GDN(n,inverse=True,parameterization='square'),_synthesis_conv(n,3))
        self.blocks=nn.ModuleList(ResidualContext(n,hidden,conditioned=True) for _ in range(3))
        copy_compatible_prefix(self.base_synthesis,old.base_synthesis)

    def forward(self,y):return super().forward(self.input_fusion(y))


def make_capacity_codec(kind='partitioned',device='cpu',checkpoint=None,seed=42):
    if kind not in {'residual','partitioned'}:raise ValueError(kind)
    model,config=make_budgeted_codec('task',device='cpu',seed=seed)
    model.adaptive_encoder=CapacityEncoder(model.adaptive_encoder,kind)
    model.adaptive_decoder=CapacityDecoder(model.adaptive_decoder,kind)
    model.capacity_kind=kind
    config['capacity_prototype']=dict(kind=kind,analysis_width=192,synthesis_width=256,
        retrieval_width=64,latent_channels=192,base_channels=128 if kind=='partitioned' else 192,
        detail_channels=64 if kind=='partitioned' else 0)
    if checkpoint is not None:
        state=torch.load(Path(checkpoint),map_location='cpu',weights_only=False)
        if state['capacity_kind']!=kind:raise ValueError('Capacity checkpoint mismatch')
        model.load_state_dict(state['codec_state'],strict=True)
    return model.to(device),config
