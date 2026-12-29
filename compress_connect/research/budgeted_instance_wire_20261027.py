"""CTF5: explicit base prior, shared-base detail prior, and one-packet control.

The no-feedback FULL packet decodes the same base then the same conditional
detail. Its extra eight-byte section directory is charged, as are all frames.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import secrets
import struct
import zlib
import numpy as np
import torch
from torch.nn import functional as F
from compress_connect.compression import conditional_rans as rans
from compress_connect.research.budgeted_instance_codec_20261027 import (
    SCHEME,RATIOS,BASE,REQUEST,DETAIL,FULL,public_mode,BudgetRepairSystem)
from compress_connect.research.instance_repair_codec_20261026 import group_shape,expand_groups,calibrated_output
from compress_connect.research.instance_repair_wire_20261026 import (
    SenderRuntime as OldSender,ReceiverRuntime as OldReceiver,SourceCache,analyze_native,conditional_field,origins)
from compress_connect.research.task_feature_wire_20261025 import HEADER,qconfig,mask_bytes
from compress_connect.research.recovery_wire_20261025 import model_id

MAGIC=b'CTF5'
CONFIG=dict(scheme=SCHEME,version=5,stride=8,ratios=RATIOS,readout_bound=.1,
    modes={0:'explicit-Z-x1',1:'explicit-Z-x2',2:'implicit-shared-base',3:'sequential-full',4:'implicit-zero'},
    base_zero_threshold=8.,importance_exponent=.25,importance_bounds=[.5,2.],shared_prior='131-to-128-zero-init')


def asset_id(system):return hashlib.sha256(model_id(system)+json.dumps(CONFIG,sort_keys=True).encode()).digest()[:16]


def frame(kind,identifier,session,height,width,shape,q,mask=b'',y=b'',z=b'',mode=None,ratio_code=0):
    mode=public_mode(kind,q) if mode is None else int(mode)
    flags=8|(mode<<4)|int(ratio_code)
    head=HEADER.pack(MAGIC,5,kind,flags,identifier,session,height,width,*shape,float(q),len(mask),len(y),len(z),0)
    body=mask+y+z
    return head[:-4]+struct.pack('<I',zlib.crc32(head[:-4]+body))+body


def parse(packet,identifier):
    if len(packet)<HEADER.size:raise ValueError('Truncated CTF5 frame')
    magic,version,kind,flags,actual,session,h,w,lh,lw,q,ml,yl,zl,crc=HEADER.unpack_from(packet)
    mode=flags>>4;ratio=flags&3
    if magic!=MAGIC or version!=5 or kind not in (BASE,REQUEST,DETAIL,FULL):raise ValueError('CTF5 profile mismatch')
    if mode not in (0,1,2,3,4) or ratio>=len(RATIOS) or flags!=(8|(mode<<4)|ratio):raise ValueError('Unknown mode, ratio or flags')
    if actual!=identifier:raise ValueError('CTF5 model/registry mismatch')
    if not (0<h<=65536 and 0<w<=65536 and math.isfinite(q) and q>0):raise ValueError('Invalid geometry or q')
    if (lh,lw)!=(math.ceil(h/64)*8,math.ceil(w/64)*8):raise ValueError('Invalid latent geometry')
    if len(packet)!=HEADER.size+ml+yl+zl:raise ValueError('CTF5 length mismatch')
    body=packet[HEADER.size:]
    if zlib.crc32(packet[:HEADER.size-4]+body)!=crc:raise ValueError('CTF5 CRC mismatch')
    count=math.prod(group_shape((lh,lw)));groups=None
    if kind in (BASE,FULL):
        if ml:raise ValueError('Base/full cannot carry a request mask')
    else:
        if ml!=math.ceil(count/8):raise ValueError('Wrong mask length')
        bits=np.unpackbits(np.frombuffer(body[:ml],dtype=np.uint8),bitorder='little')
        if bits[count:].any() or not bits[:count].any():raise ValueError('Noncanonical request mask')
        groups=torch.from_numpy(bits[:count].copy()).float().reshape(1,count)
    if kind==REQUEST:
        if mode or ratio or yl or zl:raise ValueError('A request has no coded content')
    elif kind==FULL:
        if mode!=3 or yl<=8 or bool(zl)!=(public_mode(BASE,q) in (0,1)):raise ValueError('Invalid sequential full packet')
        a,b=struct.unpack_from('<II',body,ml)
        if not a or not b or a+b+8!=yl:raise ValueError('Invalid full section directory')
    else:
        allowed=(0,1,4) if kind==BASE else (0,1,2,4)
        if ratio or mode not in allowed or not yl or bool(zl)!=(mode in (0,1)):raise ValueError('Invalid content mode or Z section')
    return dict(kind=kind,mode=mode,ratio_code=ratio,session=session,height=h,width=w,shape=(lh,lw),q=q,
        groups=groups,mask=body[:ml],y=body[ml:ml+yl],z=body[ml+yl:])


def same_geometry(a,b):
    if any(a[k]!=b[k] for k in ['session','height','width','shape']):raise ValueError('Wrong CTF5 session or geometry')


def check_detail_q(base_q,detail_q):
    base_q=float(qconfig(base_q).cold_quant_step);detail_q=float(qconfig(detail_q).cold_quant_step)
    if not any(float(qconfig(base_q*r).cold_quant_step)==float(detail_q) for r in RATIOS):
        raise ValueError('Unsupported requested detail precision')


def canonical_entropy(endpoint,kind,q,groups=None,base=None,base_q=None,mode=None):
    if endpoint.protocol_profile!=SCHEME:raise ValueError('Unsupported endpoint profile')
    q=float(qconfig(q).cold_quant_step)
    base_q=q if base_q is None else float(qconfig(base_q).cold_quant_step)
    transient={id(value):None for name in ['coding_base','coding_groups']
        if torch.is_tensor(value:=getattr(endpoint.entropy_model,name,None))}
    entropy=copy.deepcopy(endpoint.entropy_model,transient).float().cpu().eval()
    entropy.coding_kind='base' if kind==BASE else 'detail';entropy.coding_groups=None if groups is None else groups.detach().cpu()
    entropy.coding_base=None if base is None else base.detach().float().cpu()
    entropy.side_q=float(q);entropy.side_base_q=float(q if base_q is None else base_q)
    entropy.side_mode=public_mode(kind,q) if mode is None else int(mode)
    return entropy


def implicit_parameters(entropy,shape):
    h,w=shape
    if entropy.side_mode==4:z=torch.zeros(1,128,h//4,w//4)
    elif entropy.side_mode==2:
        # Only the shape is used outside the decoded-base conditional prior.
        z=entropy.hyper_analysis(torch.empty(1,1,h,w))
    else:raise ValueError('Expected an implicit prior')
    return entropy.decode_parameters(z,(h,w))


@torch.no_grad()
def encode_stream(endpoint,latent,q,kind,groups=None,base=None,base_q=None,mode=None):
    q=float(qconfig(q).cold_quant_step);entropy=canonical_entropy(endpoint,kind,q,groups,base,base_q,mode)
    value=latent.detach().float().cpu();steps=entropy.cpu_steps()*q;symbols=(value/steps).round()
    if symbols.abs().max()>32700:raise FloatingPointError('Feature symbol outside safety range')
    if entropy.side_mode not in (2,4):
        ys,zs,_,_=rans.UniformConditionalRansCodec.encode(entropy,value,qconfig(q))
        return ys[0],zs[0]
    scales,means=implicit_parameters(entropy,value.shape[-2:]);centers=(means/steps).round()
    if centers.abs().max()>32700:raise FloatingPointError('Prior center outside safety range')
    residual=(symbols.to(torch.int32)-centers.to(torch.int32)).numpy().reshape(-1)
    models=rans._scale_indexes(scales/steps)
    _,cdf,_=rans.gaussian_compact_cdf_bank(qconfig(q).rans_y_core_radius,1)
    encoded,_=rans._encode_compact_indexes(residual,models,cdf,qconfig(q).rans_y_core_radius)
    return encoded,b''


@torch.no_grad()
def decode_stream(endpoint,info,device='cpu',base=None,base_q=None):
    kind=info['kind'];q=info['q'];h,w=info['shape']
    if kind not in (BASE,DETAIL):raise ValueError('A primitive stream is base or detail')
    entropy=canonical_entropy(endpoint,kind,q,info.get('groups'),base,base_q,info['mode'])
    if info['mode'] not in (2,4):
        return rans.UniformConditionalRansCodec.decode(entropy,[info['y']],[info['z']],(1,192,h,w),(1,128,h//4,w//4),qconfig(q),'cpu').to(device)
    if info['z']:raise ValueError('Implicit prior cannot carry Z')
    scales,means=implicit_parameters(entropy,(h,w));steps=entropy.cpu_steps()*q
    centers=(means/steps).round();models=rans._scale_indexes(scales/steps)
    _,cdf,lookup=rans.gaussian_compact_cdf_bank(qconfig(q).rans_y_core_radius,1)
    residual=rans._decode_compact_indexes(info['y'],models,cdf,lookup,qconfig(q).rans_y_core_radius)
    symbols=torch.from_numpy(residual.reshape(1,192,h,w)).to(torch.int32)+centers.to(torch.int32)
    if symbols.abs().max()>32700:raise ValueError('Decoded symbol outside safety range')
    return (symbols.float()*steps).to(device)


@torch.no_grad()
def training_transaction(system,source,base_candidate,q,qd,groups):
    q=float(qconfig(q).cold_quant_step);qd=float(qconfig(qd).cold_quant_step)
    identifier=asset_id(system);h,w=source.shape[-2]*4,source.shape[-1]*4
    y,z=encode_stream(system,system.base_stream(base_candidate),q,BASE)
    packet=frame(BASE,identifier,secrets.token_bytes(16),h,w,base_candidate.shape[-2:],q,y=y,z=z)
    info=parse(packet,identifier);device=source.device;base=decode_stream(system,info,device)
    check_detail_q(q,qd)
    request=frame(REQUEST,identifier,info['session'],h,w,info['shape'],qd,mask_bytes(groups))
    candidate=system.conditional_detail(source,base);stream=system.detail_stream(candidate,groups.to(device))
    y,z=encode_stream(system,stream,qd,DETAIL,groups,base,q)
    response=frame(DETAIL,identifier,info['session'],h,w,info['shape'],qd,mask_bytes(groups),y,z)
    detail=decode_stream(system,parse(response,identifier),device,base,q)
    expected,detail_bits=system.quantize(stream,qd,'detail',groups.to(device),base,q)
    expected_base,base_bits=system.quantize(system.base_stream(base_candidate),q,'base')
    if not torch.equal(base,expected_base) or not torch.equal(detail,expected):raise AssertionError('Wire/quantizer lattice mismatch')
    return base,detail,dict(base_bytes=len(packet),request_bytes=len(request),response_bytes=len(response),payload_bytes=len(y)+len(z),
        increment_bytes=len(request)+len(response),total_bytes=len(packet)+len(request)+len(response),
        packet_sha256=[hashlib.sha256(b).hexdigest() for b in [packet,request,response]],hard_lattice_exact=True,
        base_mode=info['mode'],detail_mode=2,
        estimated_base_bytes=float(base_bits)/8+76,estimated_response_bytes=float(detail_bits)/8+76+len(mask_bytes(groups))), (packet,request,response)


class SenderRuntime(OldSender):
    def __init__(self,system,identifier):
        super().__init__(system,identifier);self.protocol_profile=SCHEME

    @torch.no_grad()
    def encode(self,image,q=4.5,nonce=None):
        if image.ndim!=4 or image.shape[:2]!=(1,3):raise ValueError('Sender needs one RGB image')
        h,w=image.shape[-2:];image=F.pad(image,(0,(-w)%64,0,(-h)%64),mode='replicate')
        source,base=analyze_native(self,image);latent=torch.cat([base,torch.zeros_like(base[:,:64])],1)
        y,z=encode_stream(self,latent,q,BASE);session=secrets.token_bytes(16) if nonce is None else nonce
        if len(session)!=16:raise ValueError('Wrong nonce length')
        packet=frame(BASE,self.asset_id,session,h,w,base.shape[-2:],q,y=y,z=z)
        return packet,SourceCache(source,packet,hashlib.sha256(packet).hexdigest(),base)

    @torch.no_grad()
    def respond(self,cache,request):
        if hashlib.sha256(cache.base_packet).hexdigest()!=cache.base_sha256:raise ValueError('Corrupt source cache')
        info=parse(cache.base_packet,self.asset_id);req=parse(request,self.asset_id)
        if info['kind']!=BASE or req['kind']!=REQUEST:raise ValueError('Wrong transaction kinds')
        same_geometry(info,req);check_detail_q(info['q'],req['q'])
        base=decode_stream(self,info,'cpu');fine=conditional_field(self,cache.source,base)
        latent=torch.cat([torch.zeros_like(base[:,:128]),fine*expand_groups(req['groups'],info['shape'])],1)
        y,z=encode_stream(self,latent,req['q'],DETAIL,req['groups'],base,info['q'])
        return frame(DETAIL,self.asset_id,req['session'],req['height'],req['width'],req['shape'],req['q'],req['mask'],y,z)

    @torch.no_grad()
    def encode_full(self,image,q=4.5,ratio_code=1):
        packet,cache=self.encode(image,q)
        return self._join_full(cache,packet,ratio_code)

    @torch.no_grad()
    def base_from_cache(self,cache,q):
        previous=parse(cache.base_packet,self.asset_id)
        value=torch.cat([cache.base_candidate,torch.zeros_like(cache.base_candidate[:,:64])],1)
        y,z=encode_stream(self,value,q,BASE)
        return frame(BASE,self.asset_id,previous['session'],previous['height'],previous['width'],previous['shape'],q,y=y,z=z)

    @torch.no_grad()
    def full_from_cache(self,cache,q=4.5,ratio_code=1):
        packet=self.base_from_cache(cache,q)
        return self._join_full(cache,packet,ratio_code)

    @torch.no_grad()
    def _join_full(self,cache,packet,ratio_code):
        if ratio_code not in range(len(RATIOS)):raise ValueError('Unknown full precision ratio')
        info=parse(packet,self.asset_id);q=info['q']
        base=decode_stream(self,info,'cpu');fine=conditional_field(self,cache.source,base)
        groups=torch.ones(1,math.prod(group_shape(info['shape'])));qd=float(qconfig(q*RATIOS[ratio_code]).cold_quant_step)
        stream=torch.cat([torch.zeros_like(base[:,:128]),fine],1)
        dy,dz=encode_stream(self,stream,qd,DETAIL,groups,base,q)
        assert not dz
        directory=struct.pack('<II',len(info['y']),len(dy))
        return frame(FULL,self.asset_id,info['session'],info['height'],info['width'],info['shape'],q,
            y=directory+info['y']+dy,z=info['z'],mode=3,ratio_code=ratio_code)


class ReceiverRuntime(OldReceiver):
    def __init__(self,system,identifier):
        super().__init__(system,identifier);self.protocol_profile=SCHEME;self.instance_increment=copy.deepcopy(system.instance_increment)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def receive_base(self,packet):
        info=parse(packet,self.asset_id)
        if info['kind']!=BASE:raise ValueError('Expected base packet')
        base=decode_stream(self,info,self.device)
        if base[:,128:].count_nonzero():raise ValueError('Non-base content in base stream')
        info['_base']=base;return base,info

    @torch.no_grad()
    def request(self,info,groups,q_detail=None):
        if not groups.sum():return b''
        if groups.numel()!=math.prod(group_shape(info['shape'])):raise ValueError('Wrong requested geometry')
        qd=info['q']*.5 if q_detail is None else q_detail;qd=float(qconfig(qd).cold_quant_step);check_detail_q(info['q'],qd)
        return frame(REQUEST,self.asset_id,info['session'],info['height'],info['width'],info['shape'],qd,mask_bytes(groups))

    @torch.no_grad()
    def receive_detail(self,info,request,response):
        req,reply=parse(request,self.asset_id),parse(response,self.asset_id)
        if req['kind']!=REQUEST or reply['kind']!=DETAIL:raise ValueError('Wrong reply role')
        same_geometry(info,req);same_geometry(req,reply);check_detail_q(info['q'],req['q'])
        if req['q']!=reply['q'] or req['mask']!=reply['mask']:raise ValueError('Reply does not answer request')
        base=info.get('_base')
        if base is None:raise ValueError('Receiver has not decoded the base')
        detail=decode_stream(self,reply,self.device,base,info['q'])
        allowed=expand_groups(req['groups'].to(detail.device),info['shape'])
        if detail[:,:128].count_nonzero() or (detail[:,128:]*(1-allowed)).count_nonzero():raise ValueError('Unrequested refinement content')
        info['detail_q']=reply['q'];info['detail_groups']=req['groups'];info['detail_kind']='detail'
        return detail

    @torch.no_grad()
    def receive_full(self,packet):
        info=parse(packet,self.asset_id)
        if info['kind']!=FULL:raise ValueError('Expected a no-feedback full packet')
        n,m=struct.unpack_from('<II',info['y']);groups=torch.ones(1,math.prod(group_shape(info['shape'])))
        binfo=dict(info,kind=BASE,mode=public_mode(BASE,info['q']),ratio_code=0,y=info['y'][8:8+n],groups=None)
        base=decode_stream(self,binfo,self.device)
        qd=float(qconfig(info['q']*RATIOS[info['ratio_code']]).cold_quant_step)
        dinfo=dict(info,kind=DETAIL,mode=2,q=qd,y=info['y'][8+n:],z=b'',groups=groups)
        detail=decode_stream(self,dinfo,self.device,base,info['q'])
        if base[:,128:].count_nonzero() or detail[:,:128].count_nonzero():raise ValueError('Full packet crosses channel roles')
        info.update(_base=base,detail_q=qd,detail_groups=groups,detail_kind='full')
        return base,info,detail

    @torch.no_grad()
    def predict(self,base,detail=None,**conditions):
        return calibrated_output(self.receiver,BudgetRepairSystem.task_features(self,base,detail,**conditions)[0])

    def _feature_tiles(self,base,detail,info=None):
        height,width=base.shape[-2:]
        if detail is not None and info is None:raise ValueError('A task increment needs public packet conditions')
        fullmask=None if detail is None else expand_groups(info['detail_groups'].to(base.device),base.shape[-2:])
        for y0 in origins(height):
            for x0 in origins(width):
                y1,x1=min(height,y0+160),min(width,x0+160);ey,ex,ey1,ex1=max(0,y0-8),max(0,x0-8),min(height,y1+8),min(width,x1+8)
                by,bx,by1,bx1=max(0,ey-1),max(0,ex-1),min(height,ey1+1),min(width,ex1+1)
                field=self.base_bridge(base[:,:128,by:by1,bx:bx1]);sy,sx=(ey-by)*2,(ex-bx)*2
                field=field[...,sy:sy+(ey1-ey)*2,sx:sx+(ex1-ex)*2];features=self.receiver.features(field)
                if detail is not None:
                    delta=self.detail_bridge(detail[:,128:,by:by1,bx:bx1])[...,sy:sy+(ey1-ey)*2,sx:sx+(ex1-ex)*2]
                    raw=self.receiver.features(field+delta)
                    features,_=self.instance_increment(features,raw,fullmask[...,ey:ey1,ex:ex1],info['q'],info['detail_q'],info['detail_kind'])
                cropped=[]
                for f,stride in zip(features,[8,16,32]):
                    sy,sx=(y0-ey)*8//stride,(x0-ex)*8//stride;h,w=(y1-y0)*8//stride,(x1-x0)*8//stride
                    cropped.append(f[...,sy:sy+h,sx:sx+w])
                yield y0,x0,cropped

    @torch.no_grad()
    def detect(self,base,info,image_id,detail=None):
        # Reuse the reviewed original tiler/NMS while making packet conditions explicit.
        from torchvision.ops import batched_nms
        from ultralytics.utils.nms import non_max_suppression
        boxes=[];scores=[];classes=[]
        for y,x,features in self._feature_tiles(base,detail,info):
            prediction=calibrated_output(self.receiver,features)[0]
            result=non_max_suppression(prediction,conf_thres=.001,iou_thres=.6,max_det=300,nc=4,end2end=bool(self.receiver.head.end2end))[0]
            if not len(result):continue
            result[:,[0,2]]+=x*8;result[:,[1,3]]+=y*8;result[:,[0,2]].clamp_(0,info['width']);result[:,[1,3]].clamp_(0,info['height'])
            result=result[(result[:,2]>result[:,0])&(result[:,3]>result[:,1])]
            boxes.append(result[:,:4]);scores.append(result[:,4]);classes.append(result[:,5].long())
        if not boxes:return []
        boxes,scores,classes=map(torch.cat,[boxes,scores,classes]);keep=batched_nms(boxes,scores,classes,.5)[:300]
        return [dict(image_id=int(image_id),category_id=(1,3,4,6)[int(classes[i])],bbox=[float(boxes[i,0]),float(boxes[i,1]),float(boxes[i,2]-boxes[i,0]),float(boxes[i,3]-boxes[i,1])],score=float(scores[i])) for i in keep]

    @torch.no_grad()
    def plan(self,base,info,rate_weight,forced=False):
        gh,gw=group_shape(base.shape[-2:]);planes={r:[base.new_zeros(1,gh,gw) for _ in range(3)] for r in RATIOS}
        for y,x,features in self._feature_tiles(base,None,info):
            output=self.receiver.head(list(features));sh,sw=group_shape(features[0].shape[-2:]);gy,gx=y//16,x//16
            for ratio,sums in planes.items():
                qd=float(qconfig(info['q']*ratio).cold_quant_step);gain,cost=self.selector(features,output,self.receiver,qd)
                sums[0][:,gy:gy+sh,gx:gx+sw]+=gain.reshape(1,sh,sw);sums[1][:,gy:gy+sh,gx:gx+sw]+=cost.reshape(1,sh,sw);sums[2][:,gy:gy+sh,gx:gx+sw]+=1
        overhead=2*(76+math.ceil(gh*gw/8));pixels=info['height']*info['width'];best=None
        for ratio,sums in planes.items():
            if forced and ratio!=.5:continue
            if not (sums[2]>0).all():raise ValueError('Planner left uncovered cells')
            gain,cost=[(v/sums[2]).flatten(1) for v in sums[:2]];payload=(cost-overhead).clamp_min(1.)
            ids=(gain/payload).argsort(-1,descending=True)[:,:max(1,math.ceil(gh*gw/4))]
            if forced:k=ids.shape[1];score=float(gain.gather(1,ids).sum())
            else:
                g=gain.gather(1,ids).cumsum(-1);c=payload.gather(1,ids).cumsum(-1)+overhead
                values=g-float(rate_weight)*c/pixels;k=int(values.argmax())+1;score=float(values[0,k-1])
                if score<=0:k=0;score=0.
            groups=torch.zeros_like(gain)
            if k:groups.scatter_(1,ids[:,:k],1.)
            candidate=(score,groups,gain,cost,float(qconfig(info['q']*ratio).cold_quant_step))
            if best is None or candidate[0]>best[0]:best=candidate
        return best[1:]


def export_endpoints(system,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False);identifier=asset_id(system)
    sender=SenderRuntime(system,identifier).cpu();receiver=ReceiverRuntime(system,identifier).cpu()
    for role,endpoint in [('sender',sender),('receiver',receiver)]:torch.save(endpoint,directory/(role+'.pth'))
    manifest=dict(asset_id=identifier.hex(),scheme=SCHEME,protocol=CONFIG,entropy_backend='canonical CPU FP32',
        roles={r:dict(sha256=hashlib.sha256((directory/(r+'.pth')).read_bytes()).hexdigest(),parameters=sum(p.numel() for p in e.parameters())) for r,e in [('sender',sender),('receiver',receiver)]})
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');return sender,receiver


def load_endpoint(directory,role,device='cpu'):
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if role not in ['sender','receiver'] or manifest['scheme']!=SCHEME or manifest['protocol']!=json.loads(json.dumps(CONFIG)):raise ValueError('Wrong endpoint role or profile')
    path=directory/(role+'.pth')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['roles'][role]['sha256']:raise ValueError('Endpoint fingerprint mismatch')
    endpoint=torch.load(path,map_location='cpu',weights_only=False)
    if not isinstance(endpoint,SenderRuntime if role=='sender' else ReceiverRuntime) or endpoint.asset_id.hex()!=manifest['asset_id']:raise ValueError('Wrong endpoint identity')
    return endpoint.to(device).eval().requires_grad_(False)


def complete_bytes(base,request=b'',response=b''):
    if bool(request)!=bool(response):raise ValueError('Incomplete measured transaction')
    return len(base)+len(request)+len(response)
