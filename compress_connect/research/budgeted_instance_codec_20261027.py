"""Joint Y/Z budgets, instance-sensitive units, and base-preserving task repair.

Independent version. Existing parameters retain their names; new receiver
increments and a small shared conditional prior are initialized to zero.
"""
from __future__ import annotations
import contextlib
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from compress_connect.research.instance_repair_codec_20261026 import (
    RepairEntropy, RepairSystem, make_system as parent_system, calibrated_output,
    branch_losses, group_shape, expand_groups, balanced_groups, quality_maps)
from compress_connect.research.fixed_instance_repair_loss_20261027 import make_fixed_support, _giou, _xyxy
from compress_connect.research.budgeted_instance_rate_20261027 import BudgetedUniformRate
from compress_connect.research.task_feature_wire_20261025 import qconfig

SCHEME='budgeted-instance-repair-v6'
RATIOS=(1.,.5,.25)
BASE,REQUEST,DETAIL,FULL=0,1,2,3


def public_mode(kind,q):
    if not math.isfinite(float(q)) or float(q)<=0:raise ValueError('Invalid q')
    q=float(qconfig(q).cold_quant_step)
    if kind==DETAIL:return 2
    if kind==BASE:return 4 if float(q)>=8 else 1
    if kind==FULL:return 3
    if kind==REQUEST:return 0
    raise ValueError('Invalid packet kind')


class BudgetEntropy(RepairEntropy):
    def importance_factor(self):
        # A shared, geometric-mean-normalized channel allocation; no per-image map.
        value=(.5*(self.task_importance_cls.detach().float().cpu()+self.task_importance_loc.detach().float().cpu())).clamp(.05,20.)
        centered=value.log()-value.log().mean()
        return (-.25*centered).exp().clamp(.5,2.).reshape(1,192,1,1)

    def effective_quant_steps(self,spatial_steps=None):
        value=super().effective_quant_steps(None)
        value=value*self.importance_factor().to(value.device)
        # One order of FP32 operations defines the shared lattice, including after
        # importance updates. Keep the learned-unit derivative on that hard value.
        canonical=self.cpu_steps().to(value.device)
        value=value+(canonical-value).detach()
        return value if spatial_steps is None else value*spatial_steps

    def cpu_steps(self):
        return super().cpu_steps()*self.importance_factor().detach().cpu()

    def z_quant_steps(self):
        return super().z_quant_steps()*(2. if int(self.side_mode)==1 else 1.)

    def hyper_analysis(self,y):
        mode=int(self.side_mode)
        if mode==4:return y.new_zeros(y.shape[0],128,y.shape[-2]//4,y.shape[-1]//4)
        if mode==2:
            base=self.coding_base
            if base is None or base.shape[-2:]!=y.shape[-2:]:raise ValueError('Shared prior needs decoded base')
            # Shared quantized base and public geometry only; no source-side feature.
            steps=self.cpu_steps()[:,:128].to(base.device)*float(self.side_base_q)
            symbols=(base[:,:128].detach().float()/steps).round()
            pooled=F.avg_pool2d(torch.asinh(symbols/8.),4)
            mask=F.avg_pool2d(expand_groups(self.coding_groups.to(base.device),base.shape[-2:]),4)
            planes=[pooled.new_full(mask.shape,math.log2(float(q))) for q in [self.side_base_q,self.side_q]]
            return self.shared_prior(torch.cat([pooled,*planes,mask],1))
        if mode not in (0,1):raise ValueError('Unsupported content mode')
        steps=self.effective_quant_steps()*float(self.side_q)
        scaled=y.float()/steps
        value=(scaled+(scaled.round()-scaled).detach())*steps
        # Same absolute CPU lattice that supplies the detector and rANS coder.
        with torch.no_grad():
            canonical_steps=self.cpu_steps()*float(self.side_q)
            canonical=(y.detach().float().cpu()/canonical_steps).round()*canonical_steps
        value=value+(canonical.to(y.device)-value).detach()
        return super().hyper_analysis(value)

    @contextlib.contextmanager
    def condition(self,kind,q,groups=None,base=None,base_q=None,mode=None):
        names=['coding_kind','coding_groups','coding_base','side_q','side_base_q','side_mode']
        previous={n:getattr(self,n,None) for n in names}
        self.coding_kind=kind;self.coding_groups=groups;self.coding_base=base
        self.side_q=float(q);self.side_base_q=float(q if base_q is None else base_q)
        self.side_mode=public_mode({'base':BASE,'detail':DETAIL}[kind],q) if mode is None else int(mode)
        try:yield self
        finally:
            for name,value in previous.items():setattr(self,name,value)

    @torch.no_grad()
    def update_importance(self,pending):
        updates=0
        for values in pending:
            for name,scores in values.items():
                if scores is None:continue
                scores=scores.detach().float().to(self.task_importance_cls.device)
                target=getattr(self,'task_importance_'+name)
                for lo,hi in [(0,128),(128,192)]:
                    piece=scores[lo:hi]
                    if float(piece.mean())<=1e-12:continue
                    normalized=(piece/piece.mean()).clamp(.05,20.)
                    target[lo:hi].mul_(.95).add_(normalized,alpha=.05);updates+=1
        self.importance_updates.add_(int(updates>0))


class ConditionalIncrement(nn.Module):
    def __init__(self,channels=(384,768),bound=.1):
        super().__init__();self.channels=channels;self.bound=bound
        self.gates=nn.ModuleList([nn.Sequential(nn.Conv2d(8,16,1),nn.SiLU(),nn.Conv2d(16,c,1)) for c in channels])
        for gate in self.gates:nn.init.zeros_(gate[-1].weight);nn.init.zeros_(gate[-1].bias)

    def forward(self,base,reply,mask,q_base,q_detail,kind='detail'):
        if kind not in ['detail','full'] or min(q_base,q_detail)<=0:raise ValueError('Invalid readout condition')
        if mask.ndim!=4 or mask.shape[1]!=1 or not ((mask==0)|(mask==1)).all():raise ValueError('Invalid increment mask')
        outputs=[];stats=[]
        for level,(b,r) in enumerate(zip(base,reply)):
            if b.shape!=r.shape:raise ValueError('Pyramid mismatch')
            if level>=2:outputs.append(b);continue
            support=F.adaptive_max_pool2d(mask.float(),b.shape[-2:])
            with torch.autocast(device_type=b.device.type,enabled=False):
                bf=b.float();delta=r.float()-bf
                rb=(bf.square().mean(1,keepdim=True)+1e-8).sqrt()
                rd=(delta.square().mean(1,keepdim=True)+1e-12).sqrt()
                cosine=(bf*delta).mean(1,keepdim=True)/(rb*rd)
                planes=torch.cat([rb.log().clamp(-12,12),(rd/rb).log().clamp(-12,12),cosine.clamp(-1,1),support,
                    rb.new_full(support.shape,math.log2(q_base)),rb.new_full(support.shape,math.log2(q_detail)),
                    rb.new_full(support.shape,float(kind=='detail')),rb.new_full(support.shape,float(kind=='full'))],1)
                increment=support*self.bound*rb*self.gates[level](planes).tanh()*delta/torch.maximum(rb,rd)
            outputs.append(b+increment.to(b.dtype));stats.append(dict(increment=increment,support=support))
        return outputs,stats


def stable_measure(receiver,output,support):
    pred,dense=output;logits=dense['scores'].float().permute(0,2,1)
    qualities=torch.cat([q.flatten(2) for q in quality_maps(receiver,dense['feats'])],-1).permute(0,2,1)
    logp=(F.logsigmoid(logits)+float(receiver.quality_power)*F.logsigmoid(qualities)).clamp_max(-1e-7)
    log_not=torch.log(-torch.expm1(logp))
    bi=support.batch_indices[:,None];ai=support.anchor_indices
    targets=F.one_hot(support.categories,logits.shape[-1]).float()[:,None]
    classification=(-(targets*logp[bi,ai]+(1-targets)*log_not[bi,ai]).mean(-1)*support.anchor_weights).sum(-1)
    boxes=_xyxy(pred[:,:4].float().permute(0,2,1))
    localization=((1-_giou(boxes[bi,ai],support.targets_xyxy[:,None]))*support.anchor_weights).sum(-1)
    bg=support.background_indices
    return dict(classification=classification,localization=localization,instance_error=classification+localization,
        background_probability=logp.exp()[bg[:,0],bg[:,1]])


def paired_losses(receiver,base_output,reply_output,support,batch,mask):
    before=stable_measure(receiver,base_output,support);after=stable_measure(receiver,reply_output,support)
    zero=reply_output[0].sum()*0
    error=after['instance_error'].mean() if len(support.gt_indices) else zero
    damage=(after['instance_error']-before['instance_error'].detach()).relu().mean() if len(support.gt_indices) else zero
    bg=(after['background_probability']-before['background_probability'].detach()).relu().square().flatten()
    background=bg.topk(min(64,len(bg))).values.mean() if len(bg) else zero
    if len(support.gt_indices):
        centers=batch['bboxes'][support.gt_indices,:2];h,w=mask.shape[-2:]
        y=(centers[:,1]*h).long().clamp(0,h-1);x=(centers[:,0]*w).long().clamp(0,w-1)
        inside=mask[support.batch_indices,0,y,x]>.5
        baseline=before['instance_error'].detach()
        margin=.05*(baseline-.05).clamp_min(0)
        gain=(after['instance_error']-baseline+margin).relu()[inside].mean() if inside.any() else zero
        signed=(baseline-after['instance_error'])[inside].mean() if inside.any() else zero
    else:gain=signed=zero
    return error+damage+.5*gain+background,dict(instance_error=error,instance_damage=damage,
        background_damage=background,gain_hinge=gain,observed_gain=signed-damage-background,before=before,after=after)


def p34_output(output):
    n=sum(math.prod(f.shape[-2:]) for f in output[1]['feats'][:2]);dense=dict(output[1])
    dense['feats']=dense['feats'][:2];dense['scores']=dense['scores'][...,:n]
    return output[0][...,:n],dense


class BudgetRepairSystem(RepairSystem):
    def quantize(self,latent,q,kind='base',groups=None,base=None,base_q=None,mode=None):
        q=float(qconfig(q).cold_quant_step);entropy=self.entropy_model
        with entropy.condition(kind,q,groups,base,base_q,mode):
            with torch.autocast(device_type=latent.device.type,enabled=False):
                y=latent.float();steps=entropy.effective_quant_steps()*q
                scaled=y/steps;value=(scaled+(scaled.round()-scaled).detach())*steps
                with torch.no_grad():
                    canonical_steps=entropy.cpu_steps()*q;symbols=(y.detach().cpu()/canonical_steps).round()
                    if symbols.abs().max()>32700:raise FloatingPointError('Symbol exceeds int16 safety range')
                    canonical=(symbols*canonical_steps).to(y.device)
                value=value+(canonical-value).detach()
                metrics=BudgetedUniformRate.rate_bits(entropy,y,value,qconfig(q),exact_forward=True)
                streams=1 if entropy.side_mode in (2,4) else 2
                # The deployed CDF path is canonical CPU FP32. Use that hard
                # forward value, with the GPU/CPU differentiable proxy derivative.
                from compress_connect.research.budgeted_instance_wire_20261027 import canonical_entropy
                with torch.no_grad():
                    canonical_model=canonical_entropy(self,BASE if kind=='base' else DETAIL,q,groups,base,base_q,entropy.side_mode)
                    exact=BudgetedUniformRate.rate_bits(canonical_model,y.detach().cpu(),canonical.detach().cpu(),qconfig(q),True)['probability_bits']
                proxy=metrics['probability_bits']
                bits=proxy+(exact.to(y.device)-proxy).detach()+8*12*streams
        return value,bits

    def task_features(self,base,detail=None,*,q_base=4.5,q_detail=None,groups=None,kind='detail'):
        shallow=self.base_bridge(base[:,:128]);bf=self.receiver.features(shallow)
        if detail is None:return bf,dict(base=bf,raw_reply=bf,increment=[])
        if q_detail is None:q_detail=q_base*.5
        if groups is None:groups=base.new_ones(base.shape[0],math.prod(group_shape(base.shape[-2:])))
        raw=self.receiver.features(shallow+self.detail_bridge(detail[:,128:]))
        repaired,stats=self.instance_increment(bf,raw,expand_groups(groups,base.shape[-2:]),float(q_base),float(q_detail),kind)
        return repaired,dict(base=bf,raw_reply=raw,increment=stats)

    def predict(self,base,detail=None,**conditions):
        features,_=self.task_features(base,detail,**conditions)
        return calibrated_output(self.receiver,features)


def make_system(reference,checkpoint=None,device='cpu',seed=42):
    system=parent_system(reference,checkpoint=None,seed=seed)
    system.__class__=BudgetRepairSystem;entropy=system.entropy_model;entropy.__class__=BudgetEntropy
    entropy.register_buffer('task_importance_cls',torch.ones(192));entropy.register_buffer('task_importance_loc',torch.ones(192))
    entropy.register_buffer('importance_updates',torch.zeros((),dtype=torch.long))
    entropy.shared_prior=nn.Conv2d(131,128,1);nn.init.zeros_(entropy.shared_prior.weight);nn.init.zeros_(entropy.shared_prior.bias)
    entropy.side_mode=1;entropy.side_q=4.5;entropy.side_base_q=4.5;entropy.coding_base=None
    system.instance_increment=ConditionalIncrement();system.detail_recovery_scheme=SCHEME;system.protocol_profile=SCHEME
    system.rate_gradient_revision='ctf5-quantized-Y-explicit-or-shared-Z'
    if checkpoint:
        package=torch.load(Path(checkpoint),map_location='cpu',weights_only=False)
        if package['scheme']==SCHEME:system.load_state_dict(package['system_state'],strict=True)
        elif package['scheme']=='instance-aligned-shallow-repair-v5':
            missing,unexpected=system.load_state_dict(package['system_state'],strict=False)
            assert not unexpected and all(n.startswith(('instance_increment.','entropy_model.shared_prior.')) or n in
                ['entropy_model.task_importance_cls','entropy_model.task_importance_loc','entropy_model.importance_updates'] for n in missing)
        else:raise ValueError('Unsupported ancestor scheme')
    return system.to(device).eval()


def optimizer_groups(system):
    from scripts.preflight_instance_repair_20261026 import optimizer_groups as old_groups
    groups=old_groups(system)
    # Preserve the old entropy group exactly for Adam migration; new prior is separate.
    new={id(p) for p in system.entropy_model.shared_prior.parameters()}
    for group in groups:group['params']=[p for p in group['params'] if id(p) not in new]
    groups += [dict(name='shared_prior',params=list(system.entropy_model.shared_prior.parameters()),lr=1e-4,base_lr=1e-4),
               dict(name='instance_increment',params=list(system.instance_increment.parameters()),lr=1e-4,base_lr=1e-4)]
    return groups


def objective(system,reference,batch,q,probe,rate_weight,query_supervision=False):
    q=float(qconfig(q).cold_quant_step);ratio=RATIOS[(probe//8)%3];qd=float(qconfig(q*ratio).cold_quant_step)
    source,y=system.analysis(batch['img']);base,bbits=system.quantize(system.base_stream(y),q)
    bs=system.base_bridge(base[:,:128]);bf=system.receiver.features(bs)
    bdet,bhard,bquality,bout_raw=branch_losses(system,reference,batch,bf);bout=calibrated_output(system.receiver,bf)
    count=math.prod(group_shape(base.shape[-2:]));full=probe%8==7
    groups=balanced_groups(probe,count,count if full else max(1,math.ceil(count/4)),source.device)
    candidate=system.conditional_detail(source,base)
    fine,fbits=system.quantize(system.detail_stream(candidate,groups),qd,'detail',groups,base,q)
    mask=expand_groups(groups,base.shape[-2:]);delta=system.detail_bridge(fine[:,128:])
    raw=system.receiver.features(bs+delta)
    repaired,increment=system.instance_increment(bf,raw,mask,q,qd,'full' if full else 'detail')
    fdet,fhard,fquality,_=branch_losses(system,reference,batch,repaired)
    fout=calibrated_output(system.receiver,repaired)
    support=make_fixed_support(bout,batch);paired,pair=paired_losses(system.receiver,bout,fout,support,batch,mask)
    # A small auxiliary task path keeps upstream detail gradients at zero gate initialization.
    rawdet,_,_,_=branch_losses(system,reference,batch,raw)
    framing=8*(84 if full else 3*76+2*math.ceil(count/8))
    pixels=batch['img'].shape[0]*batch['img'].shape[-2]*batch['img'].shape[-1]
    rate=(bbits+fbits+framing)/pixels
    loss=bdet+fdet+.1*rawdet+.5*paired+.25*(bhard+fhard)+.25*(bquality+fquality)+rate_weight*rate
    gain,cost=system.selector(bf,bout_raw,system.receiver,qd)
    pending={};sensitivity={}
    if query_supervision and torch.is_grad_enabled():
        bo,fo=p34_output(bout),p34_output(fout)
        fixed=make_fixed_support(bo,batch,strides=(8,16))
        target=stable_measure(system.receiver,bo,fixed);reply=stable_measure(system.receiver,fo,fixed)
        for name in ['classification','localization']:
            component=target[name].mean()+reply[name].mean() if len(fixed.gt_indices) else bo[0].sum()*0+fo[0].sum()*0
            gradients=torch.autograd.grad(component,[base,fine],retain_graph=True,allow_unused=True)
            values=[]
            for gradient,unquant,decoded in zip(gradients,[system.base_stream(y),system.detail_stream(candidate,groups)],[base,fine]):
                values.append(torch.zeros(192,device=base.device) if gradient is None else
                    (-(gradient.detach()*(unquant.detach()-decoded.detach()))).mean((0,2,3)).clamp_min(0))
            signal=values[0]+values[1];pending['cls' if name=='classification' else 'loc']=signal
            sensitivity[name]=dict(base=float(signal[:128].mean()),detail=float(signal[128:].mean()))
    query={}
    if query_supervision:
        from compress_connect.research.budgeted_instance_wire_20261027 import training_transaction
        selected=torch.zeros_like(groups);group=(probe//64)%count;selected[:,group]=1
        with torch.no_grad(),torch.autocast(device_type=source.device.type,enabled=False):
            real_source,real_y=system.analysis(batch['img'].float())
            ab,ad,query,_=training_transaction(system,real_source,real_y,q,qd,selected)
            before=system.predict(ab,q_base=q);after=system.predict(ab,ad,q_base=q,q_detail=qd,groups=selected)
            fixed=make_fixed_support(before,batch)
            _,actual=paired_losses(system.receiver,before,after,fixed,batch,expand_groups(selected,ab.shape[-2:]))
            observed=actual['observed_gain'].clamp(-4,4)
        loss=loss+.5*F.smooth_l1_loss(gain[0,group],observed,beta=.02)+.1*F.smooth_l1_loss(
            cost[0,group].log(),cost.new_tensor(float(query['increment_bytes'])).clamp_min(1).log(),beta=.5)
        query.update(group=int(group),observed_gain=float(observed),predicted_gain=float(gain[0,group].detach()),
            predicted_increment_bytes=float(cost[0,group].detach()),q_base=q,q_detail=qd)
    parts=dict(base_detection=bdet,full_detection=fdet,raw_reply_detection=rawdet,base_feature=pair['before']['instance_error'].mean() if len(support.gt_indices) else bdet*0,
        residual_feature=paired,instance_damage=pair['instance_damage'],background_damage=pair['background_damage'],gain_hinge=pair['gain_hinge'],
        hard_background=bhard+fhard,class_location=bquality+fquality,rate=rate,base_rate=bbits/pixels,detail_rate=fbits/pixels,
        detail_variation=(fine[:,128:]-fine[:,128:].mean((-2,-1),keepdim=True)).abs().mean(),training_instances=source.new_tensor(float(len(batch['bboxes']))))
    for l in [0,1]:
        change=repaired[l]-bf[l];raw_delta=raw[l]-bf[l]
        parts[f'p{l+3}_norm_ratio']=change.norm()/bf[l].norm().clamp_min(1e-12)
        parts[f'p{l+3}_alignment']=(change*raw_delta).sum()/(change.norm()*raw_delta.norm()).clamp_min(1e-12)
    return loss,parts,dict(base=base.detach(),fine=fine.detach(),candidate=candidate.detach(),groups=groups.detach(),query=query,
        importance_pending=pending,sensitivity=sensitivity,expected_hyper_path=public_mode(BASE,q)==1,
        q_base=q,q_detail=qd,kind='full' if full else 'detail')
