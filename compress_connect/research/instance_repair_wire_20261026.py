"""Independent endpoints, conditional answers, and canonical CPU entropy coding.

The existing 76-byte framing, region masks, CRC, and complete-byte accounting
are retained. The session field is now a per-source interaction nonce. The
scheme-bound asset ID prevents an old decoder from interpreting these packets.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import secrets
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

from compress_connect.compression.conditional_rans import UniformConditionalRansCodec
from compress_connect.research.recovery_wire_20261025 import model_id
from compress_connect.research.instance_repair_codec_20261026 import SCHEME,expand_groups,group_shape,calibrated_output
from compress_connect.research.task_feature_wire_20261025 import (
    BASE, REQUEST, DETAIL, HEADER, same_session, mask_bytes, qconfig)

FULL=3
MAGIC=b'CTF2'


def origins(length,size=160,overlap=32):return list(range(0,max(1,length-overlap),size-overlap))


def frame(kind,identifier,session,height,width,latent_shape,q,mask=b'',y=b'',z=b''):
    # Version 2 and stride flag 8 explicitly bind spatial interpretation.
    header=HEADER.pack(MAGIC,2,kind,8,identifier,session,height,width,*latent_shape,float(q),len(mask),len(y),len(z),0)
    body=mask+y+z
    return header[:-4]+struct.pack('<I',zlib.crc32(header[:-4]+body))+body


def parse(packet,identifier):
    if len(packet)<HEADER.size:raise ValueError('Truncated instance-repair header')
    magic,version,kind,flags,actual,session,h,w,lh,lw,q,ml,yl,zl,crc=HEADER.unpack_from(packet)
    if (magic,version,flags)!=(MAGIC,2,8) or kind not in (BASE,REQUEST,DETAIL,FULL):raise ValueError('Protocol profile/stride mismatch')
    if actual!=identifier:raise ValueError('Model mismatch')
    if not (0<h<=65536 and 0<w<=65536 and math.isfinite(q) and q>0):raise ValueError('Invalid geometry or quantization')
    if (lh,lw)!=(math.ceil(h/64)*8,math.ceil(w/64)*8):raise ValueError('Latent geometry mismatch')
    if len(packet)!=HEADER.size+ml+yl+zl:raise ValueError('Payload length mismatch')
    body=packet[HEADER.size:]
    if zlib.crc32(packet[:HEADER.size-4]+body)!=crc:raise ValueError('CRC mismatch')
    count=math.prod(group_shape((lh,lw)))
    if kind in (BASE,FULL):
        if ml or not yl or not zl:raise ValueError('Invalid base/full payload')
    elif ml!=math.ceil(count/8) or (kind==REQUEST and (yl or zl)) or (kind==DETAIL and (not yl or not zl)):
        raise ValueError('Invalid request/detail payload')
    groups=None
    if ml:
        bits=np.unpackbits(np.frombuffer(body[:ml],dtype=np.uint8),bitorder='little')
        if bits[count:].any() or not bits[:count].any():raise ValueError('Noncanonical request mask')
        groups=torch.from_numpy(bits[:count].copy()).float().reshape(1,count)
    return dict(kind=kind,session=session,height=h,width=w,shape=(lh,lw),q=q,groups=groups,
        mask=body[:ml],y=body[ml:ml+yl],z=body[ml+yl:])


@dataclass(frozen=True)
class SourceCache:
    source: torch.Tensor
    base_packet: bytes
    base_sha256: str
    base_candidate: torch.Tensor


def _canonical_entropy(endpoint, kind, groups=None):
    # Both endpoints compute hyperparameters/CDF indexes on the same numerical
    # backend. The large detector stays on its configured inference device.
    if getattr(endpoint,'protocol_profile',None) != SCHEME:
        raise ValueError('Unsupported split-feature endpoint protocol version')
    entropy = copy.deepcopy(endpoint.entropy_model).float().cpu().eval()
    entropy.coding_kind = {BASE:'base',DETAIL:'detail',FULL:'full'}[kind]
    entropy.coding_groups = None if groups is None else groups.cpu()
    return entropy


@torch.no_grad()
def encode_stream(endpoint, latent, q, kind, groups=None):
    entropy = _canonical_entropy(endpoint,kind,groups)
    if (latent.detach().float().cpu()/(entropy.cpu_steps()*float(q))).round().abs().max()>32700:
        raise FloatingPointError('Symbol exceeds int16 coding range')
    ys, zs, shape, _ = UniformConditionalRansCodec.encode(entropy, latent.detach().float().cpu(), qconfig(q))
    if len(ys) != 1 or tuple(shape[-2:]) != tuple(s//4 for s in latent.shape[-2:]):
        raise ValueError('Unexpected entropy stream geometry')
    return ys[0], zs[0]


@torch.no_grad()
def decode_stream(endpoint, info, device='cpu'):
    entropy = _canonical_entropy(endpoint,info['kind'],info['groups'])
    h, w = info['shape']
    decoded = UniformConditionalRansCodec.decode(entropy, [info['y']], [info['z']],
        (1, 192, h, w), (1, 128, h//4, w//4), qconfig(info['q']), 'cpu')
    return decoded.to(device)


@torch.no_grad()
def analyze_native(endpoint,image,core=896,guard=64):
    """Sender-only source extraction; CPU canvas bounds native-resolution GPU memory."""
    height,width=image.shape[-2:]
    source=torch.empty(1,384,height//4,width//4,dtype=torch.float32)
    for y0 in range(0,height,core):
        for x0 in range(0,width,core):
            y1,x1=min(height,y0+core),min(width,x0+core)
            ey0,ex0,ey1,ex1=max(0,y0-guard),max(0,x0-guard),min(height,y1+guard),min(width,x1+guard)
            f=endpoint.analysis.prefix(image[...,ey0:ey1,ex0:ex1].to(endpoint.device))
            source[...,y0//4:y1//4,x0//4:x1//4]=f[...,(y0-ey0)//4:(y1-ey0)//4,(x0-ex0)//4:(x1-ex0)//4].cpu()
    base=torch.empty(1,128,height//8,width//8)
    for y0 in range(0,height//8,128):
        for x0 in range(0,width//8,128):
            y1,x1=min(height//8,y0+128),min(width//8,x0+128)
            ey0,ex0,ey1,ex1=max(0,y0-2),max(0,x0-2),min(height//8,y1+2),min(width//8,x1+2)
            value=endpoint.analysis.base(source[...,ey0*2:ey1*2,ex0*2:ex1*2].to(endpoint.device))
            base[...,y0:y1,x0:x1]=value[...,y0-ey0:y1-ey0,x0-ex0:x1-ex0].cpu()
    return source,base


@torch.no_grad()
def conditional_field(endpoint,source,base):
    height,width=base.shape[-2:];device=next(endpoint.base_bridge.parameters()).device
    fine=torch.empty(1,64,height,width)
    for y0 in range(0,height,128):
        for x0 in range(0,width,128):
            y1,x1=min(height,y0+128),min(width,x0+128)
            ey0,ex0,ey1,ex1=max(0,y0-2),max(0,x0-2),min(height,y1+2),min(width,x1+2)
            reconstructed=endpoint.base_bridge(base[:,:128,ey0:ey1,ex0:ex1].to(device))
            residual=source[...,ey0*2:ey1*2,ex0*2:ex1*2].to(device)-reconstructed
            value=endpoint.analysis.detail(residual)
            fine[...,y0:y1,x0:x1]=value[...,y0-ey0:y1-ey0,x0-ex0:x1-ex0].cpu()
    return fine


@torch.no_grad()
def training_transaction(system,source,base_candidate,q,groups):
    """A true transaction at current weights; no deployed detector in the sender role."""
    identifier=model_id(system);h,w=source.shape[-2]*4,source.shape[-1]*4
    y,z=encode_stream(system,system.base_stream(base_candidate),q,BASE)
    packet=frame(BASE,identifier,secrets.token_bytes(16),h,w,base_candidate.shape[-2:],q,y=y,z=z)
    info=parse(packet,identifier)
    device=next(system.parameters()).device;base=decode_stream(system,info,device)
    request=frame(REQUEST,identifier,info['session'],h,w,info['shape'],q,mask=mask_bytes(groups))
    candidate=system.conditional_detail(source.to(device),base)
    stream=system.detail_stream(candidate,groups.to(device))
    y,z=encode_stream(system,stream,q,DETAIL,groups)
    response=frame(DETAIL,identifier,info['session'],h,w,info['shape'],q,mask_bytes(groups),y,z)
    detail=decode_stream(system,parse(response,identifier),device)
    expected,_=system.quantize(stream,q,kind='detail',groups=groups.to(device))
    if not torch.equal(detail,expected):raise AssertionError('CPU entropy roundtrip differs from canonical training lattice')
    return base,detail,dict(base_bytes=len(packet),request_bytes=len(request),response_bytes=len(response),
        payload_bytes=len(y)+len(z),increment_bytes=len(request)+len(response),
        total_bytes=complete_bytes(packet,request,response),packet_sha256=[hashlib.sha256(v).hexdigest() for v in [packet,request,response]],
        hard_lattice_exact=True), (packet,request,response)


class SenderRuntime(nn.Module):
    def __init__(self, system, asset_id):
        super().__init__()
        self.analysis = copy.deepcopy(system.analysis)
        self.base_bridge = copy.deepcopy(system.base_bridge)
        self.entropy_model = copy.deepcopy(system.entropy_model)
        self.asset_id = asset_id
        self.protocol_profile = SCHEME
        self.eval().requires_grad_(False)

    @property
    def device(self):
        return next(self.analysis.parameters()).device

    @torch.no_grad()
    def encode(self, image, q=4.5, nonce=None):
        if image.ndim != 4 or image.shape[:2] != (1, 3):
            raise ValueError('One RGB source image is required at the sender')
        height, width = image.shape[-2:]
        image = F.pad(image, (0, (-width)%64, 0, (-height)%64), mode='replicate')
        source, base = analyze_native(self,image)
        latent = torch.cat((base, torch.zeros_like(base[:, :64])), 1)
        ys, zs = encode_stream(self, latent, q, BASE)
        nonce = secrets.token_bytes(16) if nonce is None else nonce
        if len(nonce) != 16:
            raise ValueError('A source interaction nonce must contain sixteen bytes')
        packet = frame(BASE, self.asset_id, nonce, height, width, base.shape[-2:], q, y=ys, z=zs)
        return packet, SourceCache(source.cpu(), packet, hashlib.sha256(packet).hexdigest(),base.cpu())

    @torch.no_grad()
    def respond(self, cache, request):
        if hashlib.sha256(cache.base_packet).hexdigest() != cache.base_sha256:
            raise ValueError('Sender cache does not match its base packet')
        base_info = parse(cache.base_packet, self.asset_id)
        req = parse(request, self.asset_id)
        if req['kind'] != REQUEST:
            raise ValueError('Expected a receiver request')
        same_session(base_info, req)
        base = decode_stream(self, base_info, self.device)
        if tuple(cache.source.shape[-2:]) != tuple(s*2 for s in req['shape']):
            raise ValueError('Sender source-cache geometry mismatch')
        fine = conditional_field(self,cache.source,base)
        mask = expand_groups(req['groups'], fine.shape[-2:])
        latent = torch.cat((fine.new_zeros(1,128,*fine.shape[-2:]), fine*mask), 1)
        ys, zs = encode_stream(self, latent, req['q'], DETAIL, req['groups'])
        return frame(DETAIL, self.asset_id, req['session'], req['height'], req['width'],
                     req['shape'], req['q'], req['mask'], ys, zs)

    @torch.no_grad()
    def encode_full(self,image,q=4.5):
        base_packet,cache=self.encode(image,q)
        info=parse(base_packet,self.asset_id);base=decode_stream(self,info,'cpu')
        fine=conditional_field(self,cache.source,base)
        latent=torch.cat((base[:,:128].cpu(),fine),1)
        y,z=encode_stream(self,latent,q,FULL)
        return frame(FULL,self.asset_id,info['session'],info['height'],info['width'],info['shape'],q,y=y,z=z)


class ReceiverRuntime(nn.Module):
    def __init__(self, system, asset_id):
        super().__init__()
        self.base_bridge = copy.deepcopy(system.base_bridge)
        self.detail_bridge = copy.deepcopy(system.detail_bridge)
        self.receiver = copy.deepcopy(system.receiver)
        self.selector = copy.deepcopy(system.selector)
        self.entropy_model = copy.deepcopy(system.entropy_model)
        self.asset_id = asset_id
        self.protocol_profile = SCHEME
        self.eval().requires_grad_(False)

    @property
    def device(self):
        return next(self.base_bridge.parameters()).device

    @torch.no_grad()
    def receive_base(self, packet):
        info = parse(packet, self.asset_id)
        if info['kind'] != BASE:
            raise ValueError('Expected a base packet')
        base = decode_stream(self, info, self.device)
        if base[:,128:].count_nonzero():
            raise ValueError('Base stream contains refinement symbols')
        return base, info

    @torch.no_grad()
    def receive_full(self,packet):
        info=parse(packet,self.asset_id)
        if info['kind']!=FULL:raise ValueError('Expected a single-pass full stream')
        latent=decode_stream(self,info,self.device)
        return torch.cat((latent[:,:128],torch.zeros_like(latent[:,128:])),1),info,torch.cat((torch.zeros_like(latent[:,:128]),latent[:,128:]),1)

    @torch.no_grad()
    def request(self, info, groups):
        if not groups.sum():
            return b''
        if groups.numel() != math.prod(group_shape(info['shape'])):
            raise ValueError('Feedback region geometry mismatch')
        return frame(REQUEST, self.asset_id, info['session'], info['height'], info['width'],
                     info['shape'], info['q'], mask=mask_bytes(groups))

    @torch.no_grad()
    def receive_detail(self, base_info, request, response):
        req, answer = parse(request, self.asset_id), parse(response, self.asset_id)
        if req['kind'] != REQUEST or answer['kind'] != DETAIL:
            raise ValueError('Expected request and refinement packets')
        same_session(base_info, req)
        same_session(req, answer)
        if req['mask'] != answer['mask']:
            raise ValueError('The response answers different spatial regions')
        detail = decode_stream(self, answer, self.device)
        allowed = expand_groups(req['groups'].to(self.device), req['shape'])
        if detail[:,:128].count_nonzero() or (detail[:,128:]*(1-allowed)).count_nonzero():
            raise ValueError('Response contains unrequested symbols')
        return detail

    @torch.no_grad()
    def plan(self, base, info, rate_weight, forced=False):
        gh,gw = group_shape(base.shape[-2:])
        sums = [base.new_zeros(1,gh,gw) for _ in range(3)]
        for y0,x0,features in self._feature_tiles(base,None):
            output=self.receiver.head(list(features))
            gain,cost = self.selector(features,output,self.receiver,info['q'])
            sh,sw = group_shape(features[0].shape[-2:])
            gy,gx = y0//16,x0//16
            sums[0][:,gy:gy+sh,gx:gx+sw] += gain.reshape(1,sh,sw)
            sums[1][:,gy:gy+sh,gx:gx+sw] += cost.reshape(1,sh,sw)
            sums[2][:,gy:gy+sh,gx:gx+sw] += 1
        if not (sums[2]>0).all():
            raise ValueError('Receiver planner left uncovered spatial groups')
        gain,cost = [(value/sums[2]).flatten(1) for value in sums[:2]]
        overhead=2*(HEADER.size+math.ceil(gh*gw/8))
        cost=cost+overhead
        value=gain/cost.clamp_min(1.)
        if forced:
            count = max(1, math.ceil(gain.shape[1]/4))
            ids = value.argsort(-1, descending=True)[:,:count]
            groups = torch.zeros_like(gain).scatter_(1,ids,1.)
        else:
            ids=value.argsort(-1,descending=True)[:,:max(1,math.ceil(gain.shape[1]/4))]
            groups=torch.zeros_like(gain).scatter_(1,ids,(gain.gather(1,ids)>float(rate_weight)*cost.gather(1,ids)/(info['height']*info['width'])).float())
        return groups, gain, cost

    @torch.no_grad()
    def predict(self, base, detail=None):
        source = self.base_bridge(base[:,:128])
        if detail is not None:
            source = source+self.detail_bridge(detail[:,128:])
        features=self.receiver.features(source)
        return calibrated_output(self.receiver,features)

    def _feature_tiles(self, base, detail):
        """Native tile cores with detector halo and a separate bridge halo."""
        height,width = base.shape[-2:]
        for y0 in origins(height):
            for x0 in origins(width):
                y1,x1 = min(height,y0+160),min(width,x0+160)
                ey0,ex0,ey1,ex1 = max(0,y0-8),max(0,x0-8),min(height,y1+8),min(width,x1+8)
                by0,bx0,by1,bx1 = max(0,ey0-1),max(0,ex0-1),min(height,ey1+1),min(width,ex1+1)
                value = self.base_bridge(base[:,:128,by0:by1,bx0:bx1])
                if detail is not None:
                    value = value+self.detail_bridge(detail[:,128:,by0:by1,bx0:bx1])
                sy,sx = (ey0-by0)*2,(ex0-bx0)*2
                value = value[...,sy:sy+(ey1-ey0)*2,sx:sx+(ex1-ex0)*2]
                features = self.receiver.features(value)
                cropped = []
                for feature,stride in zip(features,[8,16,32]):
                    sy,sx = (y0-ey0)*8//stride,(x0-ex0)*8//stride
                    h,w = (y1-y0)*8//stride,(x1-x0)*8//stride
                    cropped.append(feature[...,sy:sy+h,sx:sx+w])
                yield y0,x0,cropped

    @torch.no_grad()
    def detect(self, base, info, image_id, detail=None):
        from torchvision.ops import batched_nms
        from ultralytics.utils.nms import non_max_suppression
        boxes,scores,classes = [],[],[]
        for y0,x0,features in self._feature_tiles(base,detail):
            output = calibrated_output(self.receiver,features)
            prediction = output[0] if isinstance(output,tuple) else output
            result = non_max_suppression(prediction,conf_thres=.001,iou_thres=.6,max_det=300,
                                         nc=4,end2end=bool(self.receiver.head.end2end))[0]
            if not len(result):
                continue
            result[:,[0,2]] += x0*8;result[:,[1,3]] += y0*8
            result[:,[0,2]].clamp_(0,info['width']);result[:,[1,3]].clamp_(0,info['height'])
            result = result[(result[:,2]>result[:,0])&(result[:,3]>result[:,1])]
            boxes.append(result[:,:4]);scores.append(result[:,4]);classes.append(result[:,5].long())
        if not boxes:
            return []
        boxes,scores,classes = torch.cat(boxes),torch.cat(scores),torch.cat(classes)
        keep = batched_nms(boxes,scores,classes,.5)[:300]
        mapping = (1,3,4,6)
        return [dict(image_id=int(image_id),category_id=mapping[int(classes[i])],
                     bbox=[float(boxes[i,0]),float(boxes[i,1]),float(boxes[i,2]-boxes[i,0]),
                           float(boxes[i,3]-boxes[i,1])],score=float(scores[i])) for i in keep]


def export_endpoints(system, directory):
    """The sender asset contains no detector tail, head, or selector."""
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    asset = model_id(system)
    sender = SenderRuntime(system,asset).cpu()
    receiver = ReceiverRuntime(system,asset).cpu()
    torch.save(sender,directory/'sender.pth')
    torch.save(receiver,directory/'receiver.pth')
    manifest = dict(asset_id=asset.hex(), scheme=system.detail_recovery_scheme,
        entropy_backend='canonical CPU FP32 at both endpoints',
        roles={role:dict(sha256=hashlib.sha256((directory/(role+'.pth')).read_bytes()).hexdigest(),
                        parameters=sum(p.numel() for p in endpoint.parameters()))
               for role,endpoint in [('sender',sender),('receiver',receiver)]})
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return sender,receiver


def load_endpoint(directory, role, device='cpu'):
    if role not in ('sender','receiver'):
        raise ValueError('An endpoint role must be sender or receiver')
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest['scheme'] != SCHEME:
        raise ValueError('Unsupported endpoint scheme')
    path = directory/(role+'.pth')
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['roles'][role]['sha256']:
        raise ValueError('Endpoint asset fingerprint mismatch')
    endpoint = torch.load(path,map_location='cpu',weights_only=False)
    expected = SenderRuntime if role == 'sender' else ReceiverRuntime
    if not isinstance(endpoint,expected) or endpoint.asset_id.hex() != manifest['asset_id']:
        raise ValueError('Endpoint role or model binding mismatch')
    return endpoint.to(device).eval().requires_grad_(False)


def complete_bytes(base, request=b'', response=b''):
    if bool(request) != bool(response):
        raise ValueError('A measured transaction must contain both request and response')
    return len(base)+len(request)+len(response)
