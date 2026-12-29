"""CTB6: base-only CTF5 lattice/prior, coding only the known active Y128.

No neural state changes. The receiver restores the public zero suffix locally.
The 76-byte frame, absolute lattice, public q/Z policy and CDFs are preserved;
magic/version/asset registry distinguish this wire from sealed CTF5 packets.
"""
from __future__ import annotations
import copy,hashlib,json,math,secrets,struct,zlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from compress_connect.compression import conditional_rans as rans
from compress_connect.research.budgeted_instance_codec_20261027 import SCHEME,BASE,public_mode
from compress_connect.research.budgeted_instance_wire_20261027 import (
    asset_id as legacy_asset_id,canonical_entropy,implicit_parameters,
    SenderRuntime as LegacySender,ReceiverRuntime as LegacyReceiver)
from compress_connect.research.budgeted_instance_rate_20261027 import BudgetedUniformRate
from compress_connect.research.instance_repair_wire_20261026 import SourceCache,analyze_native
from compress_connect.research.task_feature_wire_20261025 import HEADER,qconfig

MAGIC=b'CTB6'
VERSION=6
PROFILE='base-only-active128-ctb6-20261028-v1'
CONFIG=dict(profile=PROFILE,version=VERSION,coded_channels=128,reconstructed_channels=192,
    known_zero_suffix=64,stride=8,header_bytes=HEADER.size,absolute_lattice='CTF5 canonical CPU FP32',
    modes={0:'explicit-Z-x1',1:'explicit-Z-x2',4:'implicit-zero'},base_zero_threshold=8.,
    CDF='unchanged compact Gaussian, 12bit precision, Y radius31/Z radius15',
    requests=False,refinements=False,RGB_reconstruction=False)

def asset_id(system):
    return hashlib.sha256(legacy_asset_id(system)+json.dumps(CONFIG,sort_keys=True).encode()).digest()[:16]

def _base(value):
    if value.ndim!=4 or value.shape[1] not in (128,192):raise ValueError('Expected NCHW Y128 or zero-padded Y192')
    if value.shape[1]==192 and bool(value[:,128:].detach().count_nonzero()):
        raise ValueError('CTB6 cannot discard nonzero suffix content')
    return value[:,:128]

def pad_base(value):
    value=_base(value)
    return torch.cat((value,value.new_zeros(value.shape[0],64,*value.shape[-2:])),1)

class ActiveBaseEntropy(nn.Module):
    """View of existing entropy parameters, with a Y128 coding alphabet.

    The hyper-analysis still receives exactly [Y128, zero64], so the explicit
    Z stream remains the original one. This temporary view adds no parameters.
    """
    def __init__(self,full):
        super().__init__();self.full=full;self.training=full.training
        if rans._dither_parameters(full)[0] or rans._mean_centered_quantization(full):
            raise ValueError('CTB6 preserves the inherited non-dithered absolute lattice only')
    @property
    def entropy_bottleneck(self):return self.full.entropy_bottleneck
    @property
    def side_mode(self):return self.full.side_mode
    @property
    def soft_quantizer_enabled(self):return getattr(self.full,'soft_quantizer_enabled',False)
    @property
    def noise_amplitude(self):return self.full.noise_amplitude
    def effective_quant_steps(self,spatial_steps=None):
        steps=self.full.effective_quant_steps(None)[:,:128]
        return steps if spatial_steps is None else steps*spatial_steps
    def cpu_steps(self):return self.full.cpu_steps()[:,:128]
    def z_quant_steps(self):return self.full.z_quant_steps()
    def hyper_analysis(self,y):return self.full.hyper_analysis(pad_base(y))
    def decode_parameters(self,z,size):
        scales,means=self.full.decode_parameters(z,size)
        return scales[:,:128],means[:,:128]

def frame(identifier,session,height,width,shape,q,y,z=b'',mode=None):
    q=float(qconfig(q).cold_quant_step);mode=public_mode(BASE,q) if mode is None else int(mode)
    if mode not in (0,1,4):raise ValueError('Unsupported CTB6 base mode')
    if len(identifier)!=16 or len(session)!=16:raise ValueError('CTB6 identifiers have 16 bytes')
    if bool(z)!=(mode in (0,1)):raise ValueError('CTB6 Z section disagrees with mode')
    head=HEADER.pack(MAGIC,VERSION,BASE,8|(mode<<4),identifier,session,height,width,*shape,q,0,len(y),len(z),0)
    return head[:-4]+struct.pack('<I',zlib.crc32(head[:-4]+y+z))+y+z

def parse(packet,identifier):
    if len(packet)<HEADER.size:raise ValueError('Truncated CTB6 frame')
    magic,version,kind,flags,actual,session,h,w,lh,lw,q,ml,yl,zl,crc=HEADER.unpack_from(packet)
    mode=flags>>4
    if (magic,version,kind)!=(MAGIC,VERSION,BASE):raise ValueError('Wrong CTB6 profile or non-base packet')
    if mode not in (0,1,4) or flags!=(8|(mode<<4)):raise ValueError('Unknown CTB6 flags/mode')
    if actual!=identifier:raise ValueError('CTB6 model/registry mismatch')
    if not (0<h<=65536 and 0<w<=65536 and math.isfinite(q) and q>0):raise ValueError('Invalid CTB6 geometry/q')
    if (lh,lw)!=(math.ceil(h/64)*8,math.ceil(w/64)*8):raise ValueError('Invalid CTB6 latent geometry')
    if ml or yl<12 or bool(zl)!=(mode in (0,1)):raise ValueError('Invalid CTB6 sections')
    if len(packet)!=HEADER.size+yl+zl:raise ValueError('CTB6 length mismatch')
    if zlib.crc32(packet[:HEADER.size-4]+packet[HEADER.size:])!=crc:raise ValueError('CTB6 CRC mismatch')
    return dict(kind=BASE,mode=mode,session=session,height=h,width=w,shape=(lh,lw),q=q,
        y=packet[HEADER.size:HEADER.size+yl],z=packet[HEADER.size+yl:],coded_channels=128)

@torch.no_grad()
def encode_stream(endpoint,latent,q,mode=None):
    q=float(qconfig(q).cold_quant_step);value=_base(latent).detach().float().cpu()
    if value.shape[0]!=1:raise ValueError('One CTB6 image per frame')
    entropy=canonical_entropy(endpoint,BASE,q,mode=mode)
    view=ActiveBaseEntropy(entropy);steps=view.cpu_steps()*q;symbols=(value/steps).round()
    if not torch.isfinite(symbols).all() or symbols.abs().max()>32700:raise FloatingPointError('CTB6 symbol outside safety range')
    if entropy.side_mode in (0,1):
        ys,zs,_,_=rans.UniformConditionalRansCodec.encode(view,value,qconfig(q));return ys[0],zs[0]
    scales,means=implicit_parameters(entropy,value.shape[-2:]);scales,means=scales[:,:128],means[:,:128]
    centers=(means/steps).round()
    if centers.abs().max()>32700:raise FloatingPointError('CTB6 prior center outside safety range')
    residual=(symbols.to(torch.int32)-centers.to(torch.int32)).numpy().reshape(-1)
    indexes=rans._scale_indexes(scales/steps);_,cdf,_=rans.gaussian_compact_cdf_bank(qconfig(q).rans_y_core_radius,1)
    payload,_=rans._encode_compact_indexes(residual,indexes,cdf,qconfig(q).rans_y_core_radius)
    return payload,b''

@torch.no_grad()
def decode_stream(endpoint,info,device='cpu'):
    q=info['q'];h,w=info['shape'];entropy=canonical_entropy(endpoint,BASE,q,mode=info['mode'])
    view=ActiveBaseEntropy(entropy)
    if info['mode'] in (0,1):
        active=rans.UniformConditionalRansCodec.decode(view,[info['y']],[info['z']],(1,128,h,w),(1,128,h//4,w//4),qconfig(q),'cpu')
    else:
        if info['z']:raise ValueError('Implicit CTB6 cannot carry Z')
        scales,means=implicit_parameters(entropy,(h,w));steps=view.cpu_steps()*q
        centers=(means[:,:128]/steps).round();indexes=rans._scale_indexes(scales[:,:128]/steps)
        _,cdf,lookup=rans.gaussian_compact_cdf_bank(qconfig(q).rans_y_core_radius,1)
        values=rans._decode_compact_indexes(info['y'],indexes,cdf,lookup,qconfig(q).rans_y_core_radius)
        symbols=torch.from_numpy(values.reshape(1,128,h,w)).to(torch.int32)+centers.to(torch.int32)
        if symbols.abs().max()>32700:raise ValueError('Decoded CTB6 symbol outside safety range')
        active=symbols.float()*steps
    return pad_base(active).to(device)

def quantize_base(system,latent,q,mode=None):
    """Inherited hard lattice/STE; rate counts only active Y and unchanged Z.

    Returns padded Y192 and payload bits including rANS stream wrappers. The
    caller adds one 76-byte frame, just as the former base training objective.
    """
    q=float(qconfig(q).cold_quant_step);y=_base(latent).float();entropy=system.entropy_model
    with entropy.condition('base',q,mode=mode):
        with torch.autocast(device_type=y.device.type,enabled=False):
            view=ActiveBaseEntropy(entropy);steps=view.effective_quant_steps()*q
            scaled=y/steps;hard=(scaled+(scaled.round()-scaled).detach())*steps
            with torch.no_grad():
                cpu_steps=view.cpu_steps()*q;symbols=(y.detach().cpu()/cpu_steps).round()
                if not torch.isfinite(symbols).all() or symbols.abs().max()>32700:raise FloatingPointError('CTB6 training symbol outside safety range')
                canonical=(symbols*cpu_steps).to(y.device)
            hard=hard+(canonical-hard).detach()
            metric=BudgetedUniformRate.rate_bits(view,y,hard,qconfig(q),True)
            with torch.no_grad():
                cpu_view=ActiveBaseEntropy(canonical_entropy(system,BASE,q,mode=entropy.side_mode))
                exact=BudgetedUniformRate.rate_bits(cpu_view,y.detach().cpu(),canonical.detach().cpu(),qconfig(q),True)['exact_probability_bits']
            proxy=metric['probability_bits'];streams=1 if entropy.side_mode==4 else 2
            bits=proxy+(exact.to(y.device)-proxy).detach()+8*12*streams
    return pad_base(hard),bits

def _no_feedback(*args,**kwargs):raise ValueError('CTB6 is a base-only profile')

class SenderRuntime(LegacySender):
    def __init__(self,system,identifier):
        super().__init__(system,identifier);self.wire_profile=PROFILE
    @torch.no_grad()
    def encode(self,image,q=12.,nonce=None):
        if image.ndim!=4 or image.shape[:2]!=(1,3):raise ValueError('Sender needs one RGB source image')
        h,w=image.shape[-2:];image=F.pad(image,(0,(-w)%64,0,(-h)%64),mode='replicate')
        source,candidate=analyze_native(self,image);y,z=encode_stream(self,candidate,q)
        packet=frame(self.asset_id,secrets.token_bytes(16) if nonce is None else nonce,h,w,candidate.shape[-2:],q,y,z)
        return packet,SourceCache(source,packet,hashlib.sha256(packet).hexdigest(),candidate)
    @torch.no_grad()
    def base_from_cache(self,cache,q):
        if hashlib.sha256(cache.base_packet).hexdigest()!=cache.base_sha256:raise ValueError('Corrupt CTB6 source cache')
        info=parse(cache.base_packet,self.asset_id);y,z=encode_stream(self,cache.base_candidate,q)
        return frame(self.asset_id,info['session'],info['height'],info['width'],info['shape'],q,y,z)
    respond=_no_feedback
    encode_full=_no_feedback
    full_from_cache=_no_feedback
    _join_full=_no_feedback

class ReceiverRuntime(LegacyReceiver):
    def __init__(self,system,identifier):
        super().__init__(system,identifier);self.wire_profile=PROFILE
    @torch.no_grad()
    def receive_base(self,packet):
        info=parse(packet,self.asset_id);base=decode_stream(self,info,self.device);info['_base']=base
        return base,info
    @torch.no_grad()
    def detect(self,base,info,image_id,detail=None):
        if detail is not None:raise ValueError('CTB6 cannot receive refinements')
        return super().detect(base,info,image_id)
    @torch.no_grad()
    def predict(self,base,detail=None,**conditions):
        if detail is not None:raise ValueError('CTB6 cannot receive refinements')
        return super().predict(base)
    request=_no_feedback
    receive_detail=_no_feedback
    receive_full=_no_feedback
    plan=_no_feedback

def export_endpoints(system,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False);identifier=asset_id(system)
    sender=SenderRuntime(system,identifier).cpu();receiver=ReceiverRuntime(system,identifier).cpu()
    for role,endpoint in [('sender',sender),('receiver',receiver)]:torch.save(endpoint,directory/(role+'.pth'))
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(asset_id=identifier.hex(),profile=PROFILE,protocol=CONFIG,model_scheme=SCHEME,
        roles={role:dict(sha256=sha(directory/(role+'.pth')),parameters=sum(p.numel() for p in endpoint.parameters())) for role,endpoint in [('sender',sender),('receiver',receiver)]})
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');return sender,receiver

def load_endpoint(directory,role,device='cpu'):
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if role not in ('sender','receiver') or manifest['profile']!=PROFILE or manifest['protocol']!=json.loads(json.dumps(CONFIG)):raise ValueError('Wrong CTB6 endpoint role/profile')
    path=directory/(role+'.pth')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['roles'][role]['sha256']:raise ValueError('CTB6 endpoint fingerprint mismatch')
    endpoint=torch.load(path,map_location='cpu',weights_only=False)
    if not isinstance(endpoint,SenderRuntime if role=='sender' else ReceiverRuntime) or endpoint.asset_id.hex()!=manifest['asset_id']:raise ValueError('Wrong CTB6 endpoint identity')
    return endpoint.to(device).eval().requires_grad_(False)
