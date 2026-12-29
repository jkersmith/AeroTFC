"""Canonical detail coordinates and a separately calibrated discrete selector.

The feature normalization is an analysis transform: the synthesis transform
consumes its quantized coordinates directly and needs no inverse statistics.
"""
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from compress_connect.research.detail_units_codec_20261025 import make_detail_units_codec
from compress_connect.research.capacity_split_codec_20261024 import CapacityEncoder,PartitionFusion
from compress_connect.research.budgeted_mita_20261024 import stable_topk,BudgetedCodec,hard_latent,counterfactual_latent
from compress_connect.research.detail_guided_codec_20261023 import prediction_parts,feature_preservation,instance_preservation
from compress_connect.research.joint_codec_20261023 import differentiable_codec

SCHEME='canonical64-optional-bpp-v4'


def deployed_rgb_ste(value):
    with torch.autocast(device_type=value.device.type,enabled=False):
        clipped=value.float().clamp(0,1)
        return clipped+(torch.round(clipped*255)/255-clipped).detach()


class RecoveryCodec(BudgetedCodec):
    pass


def task_pixels_and_mse(raw,target):
    # Keep the restoring MSE gradient even for raw values outside [0,1].
    return deployed_rgb_ste(raw),F.mse_loss(raw.float(),target.float())


def recovery_guided_objective(codec,receiver,reference,batch,q,joint):
    raw,rate=differentiable_codec(codec,batch['img'],q)
    rec,mse=task_pixels_and_mse(raw,batch['img'])
    output=receiver(rec);rec_loss,items=receiver.loss(dict(batch,img=rec),preds=output)
    rec_loss=rec_loss.sum();raw_loss=rec_loss*0
    if joint:raw_loss=receiver.loss(batch,preds=receiver(batch['img']))[0].sum()
    with torch.no_grad():teacher=reference(batch['img'])
    _,dense=prediction_parts(output);_,dense_teacher=prediction_parts(teacher)
    feat,levels=feature_preservation(dense['feats'],dense_teacher['feats'],batch)
    cls,loc,bg,count=instance_preservation(output,teacher,batch)
    loss=rec_loss+.5*raw_loss+.05*rate+10*mse+.1*feat+.1*cls+loc+.1*bg
    parts=dict(detection_compressed=rec_loss,detection_raw=raw_loss,rate=rate,pixel_mse=mse,
        box=items[0],classification=items[1],dfl=items[2],feature=feat,instance_class=cls,
        instance_location=loc,background=bg,feature_s8=levels[0],feature_s16=levels[1],
        feature_s32=levels[2],supported_instances=rec_loss.new_tensor(float(count)))
    return loss,parts


def canonical_detail(raw,units,floor=1e-3):
    # Removing spatial DC also prevents constant offsets from serving as detail.
    with torch.autocast(device_type=raw.device.type,enabled=False):
        centered=raw.float()-raw.float().mean((-2,-1),keepdim=True)
        rms=centered.square().mean((-2,-1),keepdim=True).clamp_min(floor*floor).sqrt()
        return 2*units.float().reshape(1,64,1,1)*centered/rms


class RecoveryEncoder(CapacityEncoder):
    def forward(self,x,task_guidance_h8=None,compute_aux=True):
        source=None
        for i,layer in enumerate(self.shared):
            x=layer(x)
            if i%2:x=self.blocks[i//2](x)
            if i==3:source=x
        base=self.base_head(x)
        detail=F.gelu(self.detail_reduce(source))
        ph,pw=(-detail.shape[-2])%4,(-detail.shape[-1])%4
        if ph or pw:detail=F.pad(detail,(0,pw,0,ph),mode='replicate')
        detail=self.detail_project(F.pixel_unshuffle(detail,4))
        previous=self.retrieval.training;self.retrieval.training=False
        try:raw,cache=self.retrieval(detail,source,self.active_q,'task')
        finally:self.retrieval.training=previous
        candidate=canonical_detail(raw,self.canonical_units)
        # Recompute the small predictor in FP32, regardless of BF16 backbone mode.
        query=self.retrieval.query(detail)
        value=query.new_full((query.shape[0],1),math.log2(float(self.active_q)))
        scale,bias=self.retrieval.qcondition(value).chunk(2,1)
        query=query*(1+.1*scale.tanh()[:,:,None,None])+.1*bias.tanh()[:,:,None,None]
        qplane=query.new_full((query.shape[0],1,*query.shape[-2:]),math.log2(float(self.active_q)))
        with torch.autocast(device_type=query.device.type,enabled=False):
            predicted=F.adaptive_avg_pool2d(self.retrieval.selector(torch.cat((query.detach(),qplane),1).float()),cache['group_grid'])
            gain=2*predicted[:,0].flatten(1).tanh()
            cost=.5*predicted[:,1].flatten(1).tanh()
            rank=gain-self.routing_rate_weight*cost
        ids=stable_topk(rank.detach(),min(4,rank.shape[-1]))
        # Training-only exploration collects labels for previously unselected groups.
        if self.training and self.explore_group is not None:
            group=int(self.explore_group)%rank.shape[-1]
            for bi in range(ids.shape[0]):
                if not bool((ids[bi]==group).any()):ids[bi,-1]=group
        valid=torch.ones_like(ids,dtype=torch.float32) if self.training and self.bootstrap_routing else (rank.detach().gather(1,ids)>0).float()
        if self.training and self.explore_group is not None:
            valid=torch.where(ids==int(self.explore_group)%rank.shape[-1],torch.ones_like(valid),valid)
        hard=torch.zeros_like(rank).scatter_(1,ids,valid).detach()
        mask=F.interpolate(hard.reshape(base.shape[0],1,*cache['group_grid']),base.shape[-2:],mode='nearest')
        if self.disable_detail:mask=mask*0
        y=torch.cat((base,mask*candidate),1)
        cache.update(main=torch.cat((base,torch.zeros_like(candidate)),1),y=y,
            fine_delta=torch.cat((torch.zeros_like(base),candidate),1),group_mask=hard,selected_groups=ids,
            predicted_gain=gain,predicted_cost=cost,base_channels=128,detail_channels=64,
            raw_detail_rms=raw.detach().float().square().mean().sqrt())
        self.cache=cache
        return y,None,None


class RecoveryFusion(PartitionFusion):
    def forward(self,y):
        coordinates=y[:,128:]/self.detail_coordinate_units.reshape(1,64,1,1)
        affine=self.detail[0](coordinates)
        bias=self.detail[0].bias.to(affine.dtype).reshape(1,-1,1,1).expand_as(affine).contiguous()
        anchor=self.detail_zero_anchor.to(affine.dtype).reshape(1,-1,1,1).expand_as(affine).contiguous()
        detail=F.gelu(affine)-F.gelu(bias)+F.gelu(anchor)
        return self.merge(torch.cat((self.base(y[:,:128]),detail),1))


def install_recovery(model):
    model.__class__=RecoveryCodec
    encoder=model.adaptive_encoder
    encoder.__class__=RecoveryEncoder
    encoder.register_buffer('canonical_units',model.entropy_model.detail_units().detach().clone())
    encoder.routing_rate_weight=.5;encoder.explore_group=None;encoder.disable_detail=False;encoder.bootstrap_routing=False
    fusion=model.adaptive_decoder.input_fusion
    fusion.__class__=RecoveryFusion
    fusion.register_buffer('detail_zero_anchor',fusion.detail[0].bias.detach().clone())
    fusion.register_buffer('detail_coordinate_units',encoder.canonical_units.detach().clone())
    # These are fixed coordinate units; magnitude cannot trade against their steps.
    model.entropy_model.detail_log_unit.requires_grad_(False)
    model.detail_recovery_scheme=SCHEME
    return model


def make_recovery_codec(device='cpu',checkpoint=None,seed=42):
    model,config=make_detail_units_codec(device='cpu',seed=seed)
    install_recovery(model)
    config['detail_recovery']=dict(scheme=SCHEME,centered_spatial_rms=True,rms_floor=1e-3,
        std_in_quantization_units=2.,fixed_detail_units=True,selector_task_rate_gradients=False,
        synthesis_reads_unit_coordinates=True,training_task_input='deployed 8-bit RGB values with STE',
        rank='predicted GT-loss reduction - lambda * predicted signed marginal BPP',max_groups=4,zero_groups_allowed=True)
    if checkpoint is not None:
        state=torch.load(Path(checkpoint),map_location='cpu',weights_only=False)
        if state.get('detail_recovery_scheme')!=SCHEME:raise ValueError('Recovery scheme mismatch')
        model.load_state_dict(state['codec_state'],strict=True)
        model.adaptive_encoder.routing_rate_weight=float(state['rate_weight'])
    return model.to(device),config


def set_recovery_phase(codec,receiver,bootstrap):
    """Optimizer groups contain all parameters; this only controls current gradients."""
    for module in [codec.adaptive_encoder,codec.adaptive_decoder,codec.entropy_model]:module.requires_grad_(True)
    if bootstrap:
        codec.adaptive_encoder.requires_grad_(False);codec.adaptive_decoder.requires_grad_(False)
        codec.adaptive_encoder.detail_reduce.requires_grad_(True)
        codec.adaptive_encoder.detail_project.requires_grad_(True)
        codec.adaptive_encoder.retrieval.requires_grad_(True)
        codec.adaptive_decoder.input_fusion.detail.requires_grad_(True)
    codec.entropy_model.detail_log_unit.requires_grad_(False)
    receiver.requires_grad_(not bootstrap);receiver.eval()


def configure_recovery_probe(codec,probe,rate_weight,bootstrap=False):
    codec.adaptive_encoder.routing_rate_weight=float(rate_weight)
    codec.adaptive_encoder.bootstrap_routing=bool(bootstrap)
    codec.adaptive_encoder.explore_group=int(probe)%16 if bootstrap or int(probe)%4==0 else None


def recovery_objective(codec,receiver,reference,batch,q,*,joint=False,rate_weight=.5,probe=0):
    codec.adaptive_encoder.active_q=float(q)
    loss,parts=recovery_guided_objective(codec,receiver,reference,batch,q,joint)
    loss=loss+(rate_weight-.05)*parts['rate']
    cache=codec.adaptive_encoder.cache;group=int(probe)%cache['group_mask'].shape[-1]
    cf,included=counterfactual_latent(cache,group)
    training=codec.adaptive_decoder.training;codec.adaptive_decoder.eval()
    try:
        with torch.no_grad(),torch.autocast(device_type=batch['img'].device.type,enabled=False):
            full,full_bits=hard_latent(codec,cache['y'].detach().float(),q)
            alternative,alternative_bits=hard_latent(codec,cf.float(),q)
            full=deployed_rgb_ste(full);alternative=deployed_rgb_ste(alternative)
            full_loss=receiver.loss(dict(batch,img=full),preds=receiver(full))[0].sum()
            cf_loss=receiver.loss(dict(batch,img=alternative),preds=receiver(alternative))[0].sum()
            direction=1. if bool(included[0]) else -1.
            gain=direction*(cf_loss-full_loss);bits=direction*(full_bits-alternative_bits)
            bpp=bits/(batch['img'].shape[-2]*batch['img'].shape[-1])
    finally:codec.adaptive_decoder.train(training)
    gain_loss=F.smooth_l1_loss(cache['predicted_gain'][0,group],gain.clamp(-2,2),beta=.05)
    cost_loss=F.smooth_l1_loss(cache['predicted_cost'][0,group],bpp.clamp(-.5,.5),beta=.005)
    loss=loss+.05*gain_loss+.01*cost_loss
    with torch.no_grad():
        steps=codec.entropy_model.effective_quant_steps().float()*q
        nonzero=(torch.round(cache['y'][:,128:].detach().float()/steps[:,128:])!=0).float().mean()
        candidate_nonzero=(torch.round(cache['fine_delta'][:,128:].detach().float()/steps[:,128:])!=0).float().mean()
        base_rms=cache['y'][:,:128].detach().float().square().mean().sqrt().clamp_min(1e-9)
        detail_rms=cache['y'][:,128:].detach().float().square().mean().sqrt()
    parts.update(gain_regression=gain_loss,cost_regression=cost_loss,observed_task_gain=gain,
        observed_marginal_bits=bits,observed_marginal_bpp=bpp,
        counterfactual_baseline_gap=full_loss-parts['detection_compressed'].detach(),
        selected_groups=cache['group_mask'].sum(1).mean(),rate_weight=loss.new_tensor(rate_weight),
        detail_nonzero_symbol_fraction=nonzero,candidate_nonzero_symbol_fraction=candidate_nonzero,
        detail_to_base_rms=detail_rms/base_rms)
    return loss,parts
