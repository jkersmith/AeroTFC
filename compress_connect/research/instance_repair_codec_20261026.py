"""Instance-aligned shallow transport with jointly learned detection and replies.

New study version; the sealed v4 prototype and stopped contrast model are inputs.
The absolute quantization lattice is evaluated on CPU at both wire endpoints.
"""
from __future__ import annotations
import copy
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from compress_connect.research.split_feature_codec_20261026 import (
    make_system as make_v4, PhaseProjection, PhaseBridge, residual_feature_loss)
from compress_connect.research.detail_units_codec_20261025 import DetailUnitEntropy
from compress_connect.research.spatial_task_codec_20261025 import balanced_groups, teacher_forward

SCHEME='instance-aligned-shallow-repair-v5'
STRIDE=8
PACK=2
CELL=16


def group_shape(shape):return tuple(math.ceil(int(x)/CELL) for x in shape)
def expand_groups(groups,shape):
    h,w=group_shape(shape)
    return groups.reshape(groups.shape[0],1,h,w).repeat_interleave(CELL,-2).repeat_interleave(CELL,-1)[...,:shape[0],:shape[1]]


class RepairEntropy(DetailUnitEntropy):
    def effective_quant_steps(self,spatial_steps=None):
        value=super().effective_quant_steps(spatial_steps)
        base=self.base_log_unit.float().exp().clamp(1e-4,1.)
        return value*torch.cat((base,base.new_ones(64))).reshape(1,192,1,1)

    def decode_parameters(self,z_hat,target_size):
        scales,means=super().decode_parameters(z_hat,target_size)
        kind=getattr(self,'coding_kind',None)
        if kind in (None,'full'):return scales,means
        support=torch.zeros_like(scales,dtype=torch.bool)
        if kind=='base':support[:,:128]=True
        elif kind=='detail':support[:,128:]=expand_groups(self.coding_groups.to(scales.device),target_size).bool()
        else:raise ValueError('Unknown entropy support')
        return torch.where(support,scales,scales.new_full((),1e-9)),torch.where(support,means,means.new_zeros(()))

    def cpu_steps(self):
        if self.channel_step_logits is None:value=torch.ones(1,192,1,1)
        else:
            f=self.channel_step_logits.detach().float().cpu().sigmoid()
            value=self.quant_step_min+(self.quant_step_max-self.quant_step_min)*f
        base=self.base_log_unit.detach().float().cpu().exp().clamp(1e-4,1.)
        fine=self.detail_log_unit.detach().float().cpu().exp().clamp(1e-4,1.)
        return value*torch.cat((base,fine)).reshape(1,192,1,1)


class PackedAnalysis(PhaseProjection):
    def forward(self,source):return F.pixel_unshuffle(self.projection(source)+self.residual(source),PACK)


class PackedBridge(PhaseBridge):
    def forward(self,latent):
        value=self.projection(F.pixel_shuffle(latent,PACK))
        return value+self.residual(value)


class JointReceiver(nn.Module):
    def features(self,source):
        from torch.utils.checkpoint import checkpoint
        saved={2:source};current=source
        for index,layer in enumerate(self.tail,start=3):
            if layer.f==-1:value=current
            elif isinstance(layer.f,int):value=saved[layer.f]
            else:value=[current if key==-1 else saved[key] for key in layer.f]
            if self.training and torch.is_grad_enabled():current=checkpoint(layer,value,use_reentrant=False)
            else:current=layer(value)
            saved[index]=current
        return [saved[key] for key in self.head.f]

    def forward(self,source):
        features=self.features(source)
        return calibrated_output(self,features)


def quality_maps(receiver,features):return [module(x) for module,x in zip(receiver.qualities,features)]


def calibrated_output(receiver,features):
    output=receiver.head(list(features))
    pred,dense=output
    quality=torch.cat([x.flatten(2) for x in quality_maps(receiver,features)],-1).sigmoid()
    calibrated=pred.clone()
    calibrated[:,4:]=pred[:,4:]*quality.pow(float(receiver.quality_power))
    return calibrated,dense


class TaskValueSelector(nn.Module):
    """Receiver-only category/box support, predicted task increment and payload bytes."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(391,64,1),nn.GELU(),nn.Conv2d(64,2,1))
        nn.init.normal_(self.net[-1].weight,std=1e-3);nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():self.net[-1].bias[1]=math.log(1024.)

    def forward(self,features,output,receiver,q):
        x=features[0].detach().float();h,w=x.shape[-2:];n=h*w
        pred=output[0].detach().float()
        probability=pred[:,4:,:n].amax(1).reshape(1,1,h,w).clamp(1e-6,1-1e-6)
        entropy=-(probability*probability.log()+(1-probability)*(1-probability).log())
        quality=receiver.qualities[0](x).detach().sigmoid()
        sizes=pred[:,2:4,:n].reshape(1,2,h,w).abs()
        smallness=(sizes.prod(1,keepdim=True).clamp_min(1).sqrt()/32).log().clamp(-4,4)
        box=pred[:,:4,:n].reshape(1,4,h,w)
        spread=(box-F.avg_pool2d(box,3,1,1,count_include_pad=False)).abs().mean(1,keepdim=True)/32
        plane=x.new_full((1,1,h,w),math.log2(float(q)))
        value=torch.cat((x,probability,entropy,quality,probability-quality,smallness,spread.clamp_max(8),plane),1)
        with torch.autocast(device_type=x.device.type,enabled=False):
            value=F.avg_pool2d(self.net(value),16,16,ceil_mode=True,count_include_pad=False)
        return 4*value[:,0].flatten(1).tanh(),value[:,1].flatten(1).clamp(-2,14).exp()


class RepairSystem(nn.Module):
    def train(self,mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
        self.receiver.head.eval()
        return self

    def base_stream(self,base):return torch.cat((base[:,:128],torch.zeros_like(base[:,:64])),1)
    def detail_stream(self,detail,groups):
        return torch.cat((detail.new_zeros(detail.shape[0],128,*detail.shape[-2:]),detail[:,-64:]*expand_groups(groups,detail.shape[-2:])),1)

    def quantize(self,latent,q,kind=None,groups=None):
        from compress_connect.research.split_feature_codec_20261026 import SplitFeatureSystem
        value,bits=SplitFeatureSystem.quantize(self,latent,q,kind,groups)
        # CPU exp/multiplication/rounding defines the transmitted absolute lattice.
        # Preserve the task/rate derivative including the LSQ step derivative.
        with torch.no_grad():
            steps=self.entropy_model.cpu_steps()*float(q)
            cpu=latent.detach().float().cpu();symbols=(cpu/steps).round()
            if symbols.abs().max()>32700:raise FloatingPointError('Entropy symbol exceeds int16 safety range')
            deployed=(symbols*steps).to(latent.device)
        value=value+(deployed-value).detach()
        return value,bits

    def conditional_detail(self,source,decoded_base):
        return self.analysis.detail(source-self.base_bridge(decoded_base[:,:128]))

    def predict(self,base,detail=None):
        source=self.base_bridge(base[:,:128])
        if detail is not None:source=source+self.detail_bridge(detail[:,128:])
        features=self.receiver.features(source)
        return calibrated_output(self.receiver,features)


def make_system(reference,checkpoint=None,device='cpu',seed=42):
    parent=Path(__file__).resolve().parents[2]/'test_result/split_feature_20261026/prototype_02/initial.pth'
    system=make_v4(reference,checkpoint=parent,seed=seed)
    # These classes deliberately retain the published v4 module names for asset roles.
    system.__class__=RepairSystem
    system.analysis.base=PackedAnalysis(32)
    system.analysis.detail=PackedAnalysis(16,bias=False)
    system.base_bridge=PackedBridge(32)
    system.detail_bridge=PackedBridge(16,bias=False)
    system.selector=TaskValueSelector()
    system.receiver.__class__=JointReceiver
    system.entropy_model.__class__=RepairEntropy
    system.receiver.qualities=nn.ModuleList([nn.Conv2d(c,1,1) for c in [384,768,768]])
    for m in system.receiver.qualities:nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
    system.receiver.register_buffer('quality_power',torch.tensor(0.))
    system.coordinate_calibrated.fill_(False)
    system.detail_recovery_scheme=SCHEME
    system.protocol_profile=SCHEME
    if checkpoint:
        package=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if package['scheme']!=SCHEME:raise ValueError('Model scheme mismatch')
        system.load_state_dict(package['system_state'],strict=True)
    return system.to(device).train(False)


@torch.no_grad()
def calibrate_coordinates(system,batches,q=4.5):
    sources=[system.analysis.prefix(b['img']) for b in batches]
    def weights(source,batch):
        weight=source.new_full((1,1,*source.shape[-2:]),.1)
        for box in batch['bboxes']:
            cx,cy,bw,bh=map(float,box);h,w=source.shape[-2:]
            x0,x1=max(0,math.floor((cx-bw/2)*w)-1),min(w,math.ceil((cx+bw/2)*w)+1)
            y0,y1=max(0,math.floor((cy-bh/2)*h)-1),min(h,math.ceil((cy+bh/2)*h)+1)
            if y1>y0 and x1>x0:weight[...,y0:y1,x0:x1]+=h*w/max(1,len(batch['bboxes']))/((y1-y0)*(x1-x0))
        return weight/weight.mean()
    ws=[weights(s,b) for s,b in zip(sources,batches)]
    def covariance(values,center=True):
        x=torch.cat([v.movedim(1,-1).reshape(-1,384) for v in values]).double()
        w=torch.cat([v.flatten() for v in ws]).double()
        mean=(x*w[:,None]).sum(0)/w.sum() if center else x.new_zeros(384)
        z=x-mean
        c=(z*w[:,None]).T@z/w.sum()
        local=torch.cat([(v-F.avg_pool2d(v,5,1,2,count_include_pad=False)).movedim(1,-1).reshape(-1,384) for v in values]).double()
        c=c+.5*(local*w[:,None]).T@local/w.sum()
        _,vectors=torch.linalg.eigh(c)
        return mean.float(),vectors.flip(1).float(),x,w
    mean,basis,x,w=covariance(sources)
    b=basis[:,:32]
    system.analysis.base.projection.weight.copy_(b.T[:,:,None,None]);system.analysis.base.projection.bias.copy_(-b.T@mean)
    system.base_bridge.projection.weight.copy_(b[:,:,None,None]);system.base_bridge.projection.bias.copy_(mean)
    units=(((x.float()-mean)@b).square().mean(0).sqrt()/4).clamp(1e-4,1.)
    system.entropy_model.base_log_unit.copy_(units.repeat_interleave(4).log())
    residuals=[]
    for source in sources:
        base,_=system.quantize(system.base_stream(system.analysis.base(source)),q,kind='base')
        residuals.append(source-system.base_bridge(base[:,:128]))
    _,basis,x,_=covariance(residuals,center=False);b=basis[:,:16]
    system.analysis.detail.projection.weight.copy_(b.T[:,:,None,None]);system.detail_bridge.projection.weight.copy_(b[:,:,None,None])
    units=((x.float()@b).square().mean(0).sqrt()/4).clamp(1e-4,1.)
    system.entropy_model.detail_log_unit.copy_(units.repeat_interleave(4).log())
    system.coordinate_calibrated.fill_(True)
    return dict(training_views=len(batches),base_coordinates=32,detail_coordinates=16,pack=2,stride=8,
        objective='Foreground-weighted covariance plus local-contrast covariance; initialization only')


def local_contrast(x):return x-F.avg_pool2d(x,5,1,2,count_include_pad=False)


def branch_losses(system,reference,batch,features):
    raw=system.receiver.head(list(features));dense=raw[1]
    if reference.criterion is None:reference.criterion=reference.init_criterion()
    criterion=reference.criterion
    meta,loss,_=criterion.get_assigned_targets_and_loss(dense,batch)
    fg,gt_idx,boxes,anchor,stride=meta
    # The installed assigner returns floating empty masks when there is no GT.
    fg=fg.bool()
    scores=dense['scores'].float().permute(0,2,1)
    qualities=torch.cat([v.flatten(2) for v in quality_maps(system.receiver,features)],-1)[:,0].float()
    # `raw` is used before any NMS, so its first four planes are xywh.
    xywh=raw[0][:,:4].float().permute(0,2,1)
    predicted=torch.cat((xywh[...,:2]-xywh[...,2:]/2,xywh[...,:2]+xywh[...,2:]/2),-1)
    lo=torch.maximum(predicted[...,:2],boxes[...,:2]);hi=torch.minimum(predicted[...,2:],boxes[...,2:])
    inter=(hi-lo).clamp_min(0).prod(-1)
    union=(predicted[...,2:]-predicted[...,:2]).clamp_min(0).prod(-1)+(boxes[...,2:]-boxes[...,:2]).clamp_min(0).prod(-1)-inter
    iou=(inter/union.clamp_min(1e-6)).clamp(0,1).detach()
    valid=batch.get('valid_mask',batch['img'].new_ones(batch['img'].shape[0],1,*batch['img'].shape[-2:]))
    valid=torch.cat([F.interpolate(valid.float(),size=v.shape[-2:],mode='nearest').flatten(2) for v in features],-1)[:,0]>.5
    xy=anchor*stride
    outside=valid.clone()
    labels=[]
    for index in range(len(batch['img'])):
        bboxes=batch['bboxes'][batch['batch_idx']==index];classes=batch['cls'][batch['batch_idx']==index,0].long()
        labels.append(classes)
        for box in bboxes:
            cx,cy,bw,bh=box*box.new_tensor([batch['img'].shape[-1],batch['img'].shape[-2]]*2)
            inside=(xy[:,0]>=cx-bw/2-8)&(xy[:,0]<=cx+bw/2+8)&(xy[:,1]>=cy-bh/2-8)&(xy[:,1]<=cy+bh/2+8)
            outside[index]&=~inside
    quality_terms=[];margin_terms=[];agreement=[]
    for index in range(len(batch['img'])):
        positive=fg[index]&valid[index];negative=outside[index]&~fg[index]
        if positive.any():
            cls=labels[index][gt_idx[index,positive]]
            pos=scores[index,positive].gather(1,cls[:,None])[:,0]
            quality_terms.append(F.binary_cross_entropy_with_logits(qualities[index,positive],iou[index,positive]))
            agreement.append(F.smooth_l1_loss(pos.sigmoid(),iou[index,positive],beta=.1))
            if negative.any():
                neg=scores[index,negative]
                hard=neg.topk(min(64,len(neg)),dim=0).values
                soft=.5*(torch.logsumexp(hard/.5,dim=0)-math.log(len(hard)))
                # Equal instance exposure; crowded large boxes cannot dominate the margin.
                ids=gt_idx[index,positive]
                per=F.softplus(1.+soft[cls]-pos)
                margin_terms.extend([per[ids==instance].mean() for instance in ids.unique()])
        if negative.any():
            ids=scores[index,negative].amax(-1).topk(min(64,int(negative.sum()))).indices
            quality_terms.append(.25*F.binary_cross_entropy_with_logits(qualities[index,negative][ids],torch.zeros_like(qualities[index,negative][ids])))
    zero=scores.sum()*0
    quality=torch.stack(quality_terms).mean() if quality_terms else zero
    margin=torch.stack(margin_terms).mean() if margin_terms else zero
    agreement=torch.stack(agreement).mean() if agreement else zero
    return loss.sum(),margin,quality+.25*agreement,raw


def objective(system,reference,batch,q,probe,rate_weight,query_supervision=False):
    source,y=system.analysis(batch['img'])
    base,bbits=system.quantize(system.base_stream(y),q,kind='base')
    base_source=system.base_bridge(base[:,:128])
    bf=system.receiver.features(base_source)
    bdet,bhard,bquality,bout=branch_losses(system,reference,batch,bf)
    with torch.no_grad():
        teacher_source=reference.model[:3](batch['img'])
        _,tf=teacher_forward(reference,batch['img'])
    count=math.prod(group_shape(base.shape[-2:]))
    # One full exposure every eight batches also trains the same-permission single-pass control.
    groups=balanced_groups(probe,count,count if probe%8==7 else max(1,math.ceil(count/4)),source.device)
    candidate=system.conditional_detail(source,base)
    fine,fbits=system.quantize(system.detail_stream(candidate,groups),q,kind='detail',groups=groups)
    delta=system.detail_bridge(fine[:,128:])
    ff=system.receiver.features(base_source+delta)
    fdet,fhard,fquality,fout=branch_losses(system,reference,batch,ff)
    shallow=residual_feature_loss(base_source,teacher_source,teacher_source,batch)
    mask=expand_groups(groups,fine.shape[-2:]).repeat_interleave(2,-2).repeat_interleave(2,-1)
    residual=residual_feature_loss(delta,teacher_source-base_source.detach(),teacher_source,batch,mask)
    contrast=source.sum()*0
    for level,weight in [(0,1.),(1,.5)]:
        target=local_contrast(tf[level])
        contrast=contrast+weight*(.5*residual_feature_loss(local_contrast(bf[level]),target,tf[level],batch)+
            residual_feature_loss(local_contrast(ff[level]),target,tf[level],batch))
    pixels=batch['img'].shape[0]*batch['img'].shape[-2]*batch['img'].shape[-1]
    framing=8*(3*76+2*math.ceil(count/8))
    if probe%8==7:
        # Train the entropy distribution of the same-permission single packet,
        # rather than penalizing that control with an unseen joint distribution.
        _,joint_bits=system.quantize(torch.cat((y,candidate),1),q,kind='full')
        rate=(joint_bits+8*76)/pixels
    else:rate=(bbits+fbits+framing)/pixels
    # Selector receives only a detached base readout; actual packet labels are added separately.
    gain,cost=system.selector(bf,bout,system.receiver,q)
    loss=bdet+fdet+.5*shallow+residual+contrast+.25*(bhard+fhard)+.25*(bquality+fquality)+rate_weight*rate
    query={}
    if query_supervision:
        from compress_connect.research.instance_repair_wire_20261026 import training_transaction
        single=torch.zeros_like(groups);group=(int(probe)//64)%count;single[:,group]=1
        with torch.no_grad(),torch.autocast(device_type=source.device.type,enabled=False):
            # Both alternatives and the source observation use deployed FP32
            # arithmetic; BF16 task updates cannot become artificial gain labels.
            real_source,real_y=system.analysis(batch['img'].float())
            ab,ad,query,packets=training_transaction(system,real_source,real_y,q,single)
            before=task_utility(system.predict(ab),batch)
            after=task_utility(system.predict(ab,ad),batch)
            observed=(after-before).clamp(-4,4)
        query_loss=F.smooth_l1_loss(gain[0,group],observed,beta=.02)
        query_cost=F.smooth_l1_loss(cost[0,group].log(),cost.new_tensor(float(query['payload_bytes'])).clamp_min(1).log(),beta=.5)
        loss=loss+.5*query_loss+.1*query_cost
        query.update(group=group,observed_gain=float(observed),predicted_gain=float(gain[0,group].detach()),
            predicted_payload_bytes=float(cost[0,group].detach()),q=q)
    needed=(teacher_source-base_source.detach())*mask;actual=delta*mask
    dot=(needed.float()*actual.float()).sum()
    norms=needed.float().norm()*actual.float().norm()
    alignment=dot/norms.clamp_min(1e-12)
    amplitude=actual.float().norm()/needed.float().norm().clamp_min(1e-12)
    variation=(fine[:,128:]-fine[:,128:].mean((-2,-1),keepdim=True)).abs().mean()
    parts=dict(base_detection=bdet,full_detection=fdet,base_feature=shallow,residual_feature=residual,
        local_contrast=contrast,hard_background=bhard+fhard,class_location=bquality+fquality,
        rate=rate,base_rate=bbits/pixels,detail_rate=fbits/pixels,
        residual_alignment=alignment,residual_norm_ratio=amplitude,detail_variation=variation,
        training_instances=source.new_tensor(float(len(batch['bboxes']))))
    for level in [0,1]:
        m=F.interpolate(mask.float(),size=bf[level].shape[-2:],mode='nearest')
        need=(tf[level]-bf[level].detach()).float()*m
        change=(ff[level]-bf[level]).float()*m
        parts[f'p{level+3}_alignment']=(need*change).sum()/(need.norm()*change.norm()).clamp_min(1e-12)
        parts[f'p{level+3}_norm_ratio']=change.norm()/need.norm().clamp_min(1e-12)
    return loss,parts,dict(base=base.detach(),fine=fine.detach(),candidate=candidate.detach(),
        groups=groups.detach(),gain=gain,cost=cost,source=source.detach(),query=query)


def task_utility(output,batch):
    """Fixed GT neighborhoods and hard negatives; a training proxy, not native AP."""
    prediction=output[0].float();features=output[1]['feats'];values=[]
    from ultralytics.utils.tal import make_anchors
    anchors,stride=make_anchors(features,torch.tensor([8,16,32],device=prediction.device),.5)
    points=anchors*stride
    xywh=prediction[:,:4].permute(0,2,1)
    boxes=torch.cat((xywh[...,:2]-xywh[...,2:]/2,xywh[...,:2]+xywh[...,2:]/2),-1)
    for index in range(len(batch['img'])):
        negative=torch.ones(len(points),dtype=torch.bool,device=points.device)
        for box,cls in zip(batch['bboxes'][batch['batch_idx']==index],batch['cls'][batch['batch_idx']==index,0].long()):
            cx,cy,bw,bh=box*box.new_tensor([batch['img'].shape[-1],batch['img'].shape[-2]]*2)
            target=torch.stack((cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2))
            inside=(points[:,0]>=target[0]-8)&(points[:,0]<=target[2]+8)&(points[:,1]>=target[1]-8)&(points[:,1]<=target[3]+8)
            negative&=~inside
            near=(points[:,0]-cx).abs()<=stride[:,0]*1.5
            near&=(points[:,1]-cy).abs()<=stride[:,0]*1.5
            if not near.any():continue
            selected=boxes[index,near]
            inter=(torch.minimum(selected[:,2:],target[2:])-torch.maximum(selected[:,:2],target[:2])).clamp_min(0).prod(-1)
            area=(selected[:,2:]-selected[:,:2]).clamp_min(0).prod(-1)
            iou=inter/(area+bw*bh-inter).clamp_min(1e-6)
            weight=1./(1.+bw*bh/1024.)
            values.append(weight*(prediction[index,4+cls,near]*iou).max())
        valid=batch.get('valid_mask')
        if valid is not None:
            v=torch.cat([F.interpolate(valid[index:index+1].float(),size=f.shape[-2:],mode='nearest').flatten() for f in features])>.5
            negative&=v
        if negative.any():
            false=prediction[index,4:,negative].amax(0)
            values.append(-.25*false.topk(min(32,len(false))).values.mean())
    return torch.stack(values).sum() if values else prediction.sum()*0
