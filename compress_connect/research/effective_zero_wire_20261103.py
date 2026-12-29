"""EZI1 diagnostic wire: omit only exactly zero Y128 channels; never edit CTB6."""
import hashlib,json,struct,zlib,math
import numpy as np
import torch
from compress_connect.compression import conditional_rans as rans
from compress_connect.research.base128_wire_20261028 import ActiveBaseEntropy
from compress_connect.research.budgeted_instance_wire_20261027 import canonical_entropy,implicit_parameters
from compress_connect.research.task_feature_wire_20261025 import HEADER,BASE,qconfig
CONFIG={'profile':'EZI1-exact-zero-channel-diagnostic-20261103-v1','channels':128,'mask_bytes':16,'prior':'same CTB6 implicit-zero-Z, scale-only, compact Gaussian integer CDF','radius':31,'header_bytes':76,'exact_symbols_only':True,'scope':'experimental byte-accounting, not formal deployment format'}
def asset_id(endpoint):return hashlib.sha256(endpoint.asset_id+json.dumps(CONFIG,sort_keys=True).encode()).digest()[:16]
def indexes(endpoint,q,shape):
 entropy=canonical_entropy(endpoint,BASE,float(q),mode=4);view=ActiveBaseEntropy(entropy)
 scales,means=implicit_parameters(entropy,shape);assert not means[:,:128].count_nonzero()
 steps=view.cpu_steps()*float(q);return rans._scale_indexes(scales[:,:128]/steps).reshape(128,*shape)
def encode_symbols(endpoint,symbols,q,height,width,session,keep):
 a=np.asarray(symbols,dtype=np.int16);q=float(qconfig(q).cold_quant_step);shape=a.shape[-2:]
 if a.shape!=(128,*shape) or shape!=(math.ceil(height/64)*8,math.ceil(width/64)*8):raise ValueError('shape')
 keep=np.asarray(keep,dtype=bool);assert keep.shape==(128,) and keep.any()
 if np.count_nonzero(a[~keep]):raise ValueError('only exact zero channels can be omitted')
 idx=indexes(endpoint,q,shape);_,cdf,_=rans.gaussian_compact_cdf_bank(31,1)
 payload,_=rans._encode_compact_indexes(a[keep].astype(np.int32).reshape(-1),idx[keep].reshape(-1),cdf,31)
 mask=np.packbits(keep,bitorder='little').tobytes();assert len(mask)==16
 head=HEADER.pack(b'EZI1',1,BASE,8,asset_id(endpoint),session,height,width,*shape,q,16,len(payload),0,0)
 body=mask+payload;return head[:-4]+struct.pack('<I',zlib.crc32(head[:-4]+body))+body
def decode_symbols(endpoint,packet):
 if len(packet)<HEADER.size+16+12:raise ValueError('truncated')
 magic,version,kind,flags,identifier,session,h,w,lh,lw,q,ml,yl,zl,crc=HEADER.unpack_from(packet)
 if (magic,version,kind,flags)!=(b'EZI1',1,BASE,8) or identifier!=asset_id(endpoint):raise ValueError('wire/model binding')
 if ml!=16 or zl or (lh,lw)!=(math.ceil(h/64)*8,math.ceil(w/64)*8) or len(packet)!=HEADER.size+ml+yl:raise ValueError('length/shape')
 if zlib.crc32(packet[:HEADER.size-4]+packet[HEADER.size:])!=crc:raise ValueError('CRC')
 keep=np.unpackbits(np.frombuffer(packet[HEADER.size:HEADER.size+16],dtype=np.uint8),bitorder='little').astype(bool)
 if not keep.any():raise ValueError('empty support')
 idx=indexes(endpoint,q,(lh,lw));_,cdf,lookup=rans.gaussian_compact_cdf_bank(31,1)
 values=rans._decode_compact_indexes(packet[HEADER.size+16:],idx[keep].reshape(-1),cdf,lookup,31)
 a=np.zeros((128,lh,lw),dtype=np.int16);a[keep]=values.reshape(int(keep.sum()),lh,lw)
 return a,{'q':q,'height':h,'width':w,'session':session,'keep':keep,'header_bytes':HEADER.size,'mask_bytes':16,'payload_bytes':yl}
