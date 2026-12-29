import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_convert,box_iou,batched_nms
from compress_connect.research.instance_repair_codec_20261026 import quality_maps
def features(receiver,y,info):
    for ty,tx,ff in receiver._feature_tiles(y,None,info):
        activations=[]
        hooks=[block[-1].register_forward_pre_hook(lambda m,a:activations.append(a[0])) for block in receiver.receiver.head.cv3]
        try:raw=receiver.receiver.head(list(ff))[0][0].T
        finally:
            for handle in hooks:handle.remove()
        assert len(activations)==3
        fm=torch.cat([F.pad(f[0].flatten(1).T,(0,768-f.shape[1])) for f in ff])
        cls=torch.cat([f[0].flatten(1).T for f in activations])
        quality=torch.cat([v.flatten() for v in quality_maps(receiver.receiver,ff)]).sigmoid()
        geom=box_convert(raw[:,:4],'cxcywh','xyxy')
        geom[:,0::2].add_(tx*8).clamp_(0,info['width'])
        geom[:,1::2].add_(ty*8).clamp_(0,info['height'])
        # Fixed class-agnostic decoded boxes. No test labels or source pixels enter the readout.
        x=torch.cat([F.normalize(fm)*20,F.normalize(cls)*20,raw[:,4:].clamp_min(1e-7).log()/5,
                     quality[:,None],raw[:,2:4].clamp_min(1).log()/4],1)
        valid=(geom[:,2:]>geom[:,:2]).all(1)
        yield geom[valid],x[valid],raw[valid,4:].amax(1)

def sample(x,boxes,score,gt,rng):
    pos=torch.zeros(len(boxes));cls=torch.zeros(len(boxes),dtype=torch.long)
    if len(gt):
        valid=gt[:,4]>0
        if valid.any():
            pos,assign=box_iou(boxes,gt[valid,:4]).max(1)
            cls=1+(gt[valid,4][assign]==9).long()
        if (~valid).any():
            cover=box_iou(boxes,gt[~valid,:4]).amax(1)
            pos[(cover>.3)&(pos<.5)]=.4
    a=torch.where(pos>=.5)[0];b=torch.where(pos<.3)[0]
    a=a[pos[a].argsort(descending=True)[:64]]
    hard=b[score[b].argsort(descending=True)[:80]]
    b=torch.cat([hard,b[torch.randperm(len(b),generator=rng)[:48]]]).unique()
    cls[b]=0
    idx=torch.cat([a,b])
    return x[idx].half(),cls[idx]

def model():
    return nn.Sequential(nn.Linear(1159,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,3))

def detect_extra(m,y,info,iid,path):
    h=model()
    h.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    h.to(m.device).eval()
    out=[]
    for boxes,x,_ in features(m,y,info):
        sc,cl=h(x).softmax(-1)[:,1:].max(1)
        idx=torch.where(sc>=.001)[0]
        sel=idx[batched_nms(boxes[idx],sc[idx],cl[idx],.6)[:300]]
        out.append(torch.cat([boxes[sel],sc[sel,None],cl[sel,None].float()],1))
    a=torch.cat(out);sel=batched_nms(a[:,:4],a[:,4],a[:,5].long(),.5)[:300]
    preds=[dict(image_id=iid,category_id=[5,9][int(v[5])],bbox=[float(v[0]),float(v[1]),float(v[2]-v[0]),float(v[3]-v[1])],score=float(v[4])) for v in a[sel].cpu().numpy()]

    return preds
