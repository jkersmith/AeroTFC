"""CTB6-aware base objective and rate admission; no training entry point."""
import math
import torch
from compress_connect.research.base128_wire_20261028 import quantize_base
from compress_connect.research.task_feature_wire_20261025 import qconfig,HEADER
from compress_connect.research.instance_repair_codec_20261026 import branch_losses,calibrated_output
from compress_connect.research.fixed_instance_repair_loss_20261027 import make_fixed_support
from compress_connect.research.budgeted_instance_codec_20261027 import stable_measure

def from_candidate(system,reference,batch,candidate,q,rate_weight):
    base,bits=quantize_base(system,candidate,q);features,_=system.task_features(base)
    features=[f.float() for f in features]
    det,bg,quality,_=branch_losses(system,reference,batch,features)
    task=det+.25*bg+.25*quality
    pixels=batch['img'].shape[0]*batch['img'].shape[-2]*batch['img'].shape[-1]
    complete=(bits+8*HEADER.size)/pixels;loss=task+float(rate_weight)*complete
    with torch.no_grad():
        output=calibrated_output(system.receiver,[f.detach() for f in features]);support=make_fixed_support(output,batch)
        m=stable_measure(system.receiver,output,support)
        values={name:float(m[key].mean()) if len(support.gt_indices) else 0. for name,key in [('instance_error','instance_error'),('classification_error','classification'),('localization_error','localization')]}
        values['instances']=len(batch['bboxes'])
    return loss,dict(task=task,base_detection=det,hard_background=bg,quality_calibration=quality,base_complete_rate=complete),values,base

@torch.no_grad()
def fit_training_q(system,candidate,pixels,target,iterations=8,max_q=65536.):
    """GT-free base cost, excluding the public zero suffix. Not a drift repair.

    A future training controller must separately enforce its accepted q/scale
    trust region. Extending a q range never certifies a good task operating point.
    """
    cap=math.floor(float(target)*pixels/8);safe=cap-2.01;trials={}
    def cost(q):
        q=float(qconfig(q).cold_quant_step)
        if q not in trials:
            _,bits=quantize_base(system,candidate.detach(),q)
            trials[q]=float(bits)/8+HEADER.size
        return trials[q]
    lo,hi=8.,min(64.,max_q)
    if max_q<8 or cap<=HEADER.size:raise ValueError('Invalid CTB6 admission domain/cap')
    if cost(lo)<=safe:return lo,dict(target_bpp=target,byte_cap=cap,estimated_bytes=cost(lo),trials=len(trials),lower_bound_hit=True,profile='CTB6/Y128')
    while cost(hi)>safe:
        if hi>=max_q:raise FloatingPointError('Cannot admit CTB6 in declared q domain')
        hi=min(hi*2,max_q)
    for _ in range(iterations):
        mid=float(qconfig((lo+hi)/2).cold_quant_step)
        if cost(mid)<=safe:hi=mid
        else:lo=mid
    return hi,dict(target_bpp=target,byte_cap=cap,estimated_bytes=cost(hi),trials=len(trials),lower_bound_hit=False,profile='CTB6/Y128')
