"""Frozen TAL supports and group perturbation metrics; no training objective changes."""
from types import SimpleNamespace
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.cfg import get_cfg
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.metrics import bbox_iou
from torchvision.ops import batched_nms
from ultralytics.utils.nms import non_max_suppression
from compress_connect.research.instance_repair_codec_20261026 import quality_maps
PALETTE=(8.,9.2646484375,10.064453125,11.0966796875,12.5732421875,14.,16.)
DEFAULT_INDEX=3
CATEGORIES=(1,3,4,6)
def group_slice(g,h,w):
 cell,c=divmod(int(g),32);r,s=divmod(cell,4)
 return slice(c*4,c*4+4),slice(r*h//4,(r+1)*h//4),slice(s*w//4,(s+1)*w//4)
def q_field(config,h,w):
 config=np.asarray(config,dtype=np.uint8);assert config.shape==(512,) and config.max()<len(PALETTE)
 field=np.empty((128,h,w),dtype=np.float32)
 for g,qi in enumerate(config):field[group_slice(g,h,w)]=PALETTE[int(qi)]
 return field
def quantized_candidates(y,unit):
 return [(y/(unit*float(q))).round()*(unit*float(q)) for q in PALETTE]
def criterion_for(receiver):
 class Adapter(nn.Module):
  def __init__(self,head):
   super().__init__();self.model=nn.ModuleList([head]);self.args=get_cfg();self.args.box=7.5;self.args.cls=.5;self.args.dfl=1.5
 adapter=Adapter(receiver.receiver.head)
 criterion=v8DetectionLoss(adapter);assert criterion.reg_max==1
 return criterion
def tile_targets(anns,ty,tx,h,w,original_h,original_w,device):
 # Same fixed geometry for all interventions, with explicit padding/crowd exclusion.
 x0,y0=tx*8,ty*8;targets=[];ignore=[]
 for a in anns:
  x,y,bw,bh=a['bbox'];x1,y1=max(x,x0),max(y,y0);x2,y2=min(x+bw,x0+w),min(y+bh,y0+h)
  if x2<=x1 or y2<=y1:continue
  clipped=[x1-x0,y1-y0,x2-x0,y2-y0]
  if a.get('iscrowd') or a.get('ignore') or (x2-x1)*(y2-y1)<.25*a['area']:ignore.append(clipped);continue
  if a['category_id'] not in CATEGORIES:continue
  targets.append((a['id'],CATEGORIES.index(a['category_id']),[(x1+x2-2*x0)/(2*w),(y1+y2-2*y0)/(2*h),(x2-x1)/w,(y2-y1)/h]))
 batch={'batch_idx':torch.zeros(len(targets),device=device),'cls':torch.tensor([t[1] for t in targets],device=device,dtype=torch.float32).reshape(-1,1),'bboxes':torch.tensor([t[2] for t in targets],device=device,dtype=torch.float32).reshape(-1,4)}
 return batch,ignore,[t[0] for t in targets],(min(w,original_w-x0),min(h,original_h-y0))
class FrozenTileSupport:
 @classmethod
 @torch.no_grad()
 def create(cls,criterion,output,batch,ignored,annotation_ids,valid_wh,ty,tx):
  self=cls();pred,dense=output;device=pred.device
  scores=dense['scores'].permute(0,2,1).contiguous();dist=dense['boxes'].permute(0,2,1).contiguous()
  anchors,stride=make_anchors(dense['feats'],criterion.stride,.5);imgsz=torch.as_tensor(dense['feats'][0].shape[-2:],device=device,dtype=scores.dtype)*criterion.stride[0]
  targets=torch.cat([batch['batch_idx'].reshape(-1,1),batch['cls'],batch['bboxes']],1);targets=criterion.preprocess(targets,1,imgsz[[1,0,1,0]])
  labels,boxes=targets.split((1,4),2);mask=boxes.sum(2,keepdim=True)>0;pb=criterion.bbox_decode(anchors,dist)
  label,tb,ts,fg,gi=criterion.assigner(scores.detach().sigmoid(),pb.detach()*stride,anchors*stride,labels,boxes,mask)
  points=anchors*stride;valid=(points[:,0]<valid_wh[0])&(points[:,1]<valid_wh[1])
  for x1,y1,x2,y2 in ignored:valid&=~((points[:,0]>=x1)&(points[:,0]<=x2)&(points[:,1]>=y1)&(points[:,1]<=y2))
  valid=valid[None];ts=ts*valid[...,None];fg=fg.bool()&valid
  self.anchors=anchors.detach();self.stride=stride.detach();self.imgsz=imgsz.detach();self.target_boxes=tb.detach();self.target_scores=ts.detach();self.fg=fg.detach();self.valid=valid.detach();self.labels=label.detach().long();self.ref_probability=scores.sigmoid().detach();self.ref_boxes=(pb*stride).detach()
  self.feature_shapes=[tuple(v.shape[-2:]) for v in dense['feats']];self.ty=int(ty);self.tx=int(tx);self.annotation_ids=annotation_ids;self.covered_annotation_ids=sorted({annotation_ids[int(i)] for i in gi[fg].tolist()}) if fg.any() else []
  return self
 def fingerprint(self):
  h=hashlib.sha256()
  for v in self.__dict__.values():
   if torch.is_tensor(v):h.update(v.detach().cpu().contiguous().numpy().tobytes())
  return h.hexdigest()
 def cpu_dict(self):return {k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in self.__dict__.items()}
 @classmethod
 def from_dict(cls,data,device):
  self=cls();self.__dict__.update({k:v.to(device) if torch.is_tensor(v) else v for k,v in data.items()});return self
 def measure(self,criterion,output):
  pred,dense=output;assert [tuple(v.shape[-2:]) for v in dense['feats']]==self.feature_shapes
  scores=dense['scores'].permute(0,2,1).contiguous();dist=dense['boxes'].permute(0,2,1).contiguous();boxes=criterion.bbox_decode(self.anchors,dist)
  norm=self.target_scores.sum().clamp_min(1.);classification=(criterion.bce(scores,self.target_scores)*self.valid[...,None]).sum()/norm
  zero=scores.sum()*0
  if self.fg.any():
   ciou,ltrb=criterion.bbox_loss(dist,boxes,self.anchors,self.target_boxes/self.stride,self.target_scores,norm,self.fg,self.imgsz,self.stride)
   predicted=boxes*self.stride;label=self.labels[self.fg];p=scores.sigmoid()[self.fg].gather(1,label[:,None])[:,0];reference=self.ref_probability[self.fg].gather(1,label[:,None])[:,0]
   coordinate=((predicted[self.fg]-self.ref_boxes[self.fg]).abs()/self.imgsz[[1,0,1,0]]).mean()
   agreement=bbox_iou(predicted[self.fg],self.ref_boxes[self.fg],xywh=False,CIoU=False).mean()
   fgchange=(p-reference).abs().mean()
  else:ciou=ltrb=coordinate=fgchange=zero;agreement=zero+1
  p=self.ref_probability.clamp(1e-6,1-1e-6);q=scores.sigmoid().clamp(1e-6,1-1e-6);m=(p+q)/2
  js=.5*(p*(p/m).log()+(1-p)*((1-p)/(1-m)).log()+q*(q/m).log()+(1-q)*((1-q)/(1-m)).log())
  js=(js*self.valid[...,None]).sum()/(self.valid.sum().clamp_min(1)*scores.shape[-1])
  return {'detection':7.5*ciou+.5*classification+1.5*ltrb,'classification_bce':classification,'ciou_loss':ciou,'normalized_ltrb_l1':ltrb,'class_js':js,'foreground_probability_abs_change':fgchange,'normalized_box_l1_change':coordinate,'reference_box_iou':agreement}
def detector_tile(receiver,features,ty,tx,info):
 raw=receiver.receiver.head(list(features));quality=torch.cat([v.flatten(2) for v in quality_maps(receiver.receiver,features)],-1).sigmoid();p=raw[0].clone();p[:,4:]*=quality.pow(float(receiver.receiver.quality_power))
 result=non_max_suppression(p,conf_thres=.001,iou_thres=.6,max_det=300,nc=4,end2end=False)[0]
 if len(result):
  result[:,[0,2]]+=tx*8;result[:,[1,3]]+=ty*8;result[:,[0,2]].clamp_(0,info['width']);result[:,[1,3]].clamp_(0,info['height']);result=result[(result[:,2]>result[:,0])&(result[:,3]>result[:,1])]
 return raw,result
def merge_predictions(tiles,iid):
 if not tiles:return []
 z=torch.cat(tiles);keep=batched_nms(z[:,:4],z[:,4],z[:,5].long(),.5)[:300]
 return [dict(image_id=int(iid),category_id=CATEGORIES[int(v[5])],bbox=[float(v[0]),float(v[1]),float(v[2]-v[0]),float(v[3]-v[1])],score=float(v[4])) for v in z[keep].detach().cpu().numpy()]
def measure_image(receiver,criterion,base,supports,info,iid,want_predictions=False):
 totals={};tiles=[]
 for (ty,tx,features),support in zip(receiver._feature_tiles(base,None,info),supports):
  assert (ty,tx)==(support.ty,support.tx)
  if want_predictions:output,pred=detector_tile(receiver,features,ty,tx,info);tiles.append(pred)
  else:output=receiver.receiver.head(list(features))
  for k,v in support.measure(criterion,output).items():totals[k]=totals.get(k,0.)+float(v.detach())/len(supports)
 return totals,merge_predictions(tiles,iid) if want_predictions else None
