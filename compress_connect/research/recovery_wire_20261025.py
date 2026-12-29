"""Model-bound envelope around the existing complete rANS/FEC container."""
import hashlib
from pathlib import Path
import struct
import torch
from compress_connect.inference import compress_tiled as inner_compress,decompress_tiled_rgb as inner_decode

HEADER=struct.Struct('<4sBBH16sQ')
MAGIC=b'CCR2'


def model_id(model):
    tensors=list(model.named_parameters())+list(model.named_buffers())
    signature=tuple((n,id(t),t._version,str(t.device),str(t.dtype)) for n,t in tensors)
    cached=getattr(model,'_wire_model_id_cache',None)
    if cached is not None and cached[0]==signature:return cached[1]
    digest=hashlib.sha256(str(getattr(model,'detail_recovery_scheme','unknown')).encode())
    for name,tensor in sorted(tensors,key=lambda x:x[0]):
        value=tensor.detach().cpu().contiguous()
        digest.update(name.encode()+str(value.dtype).encode()+str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    value=digest.digest()[:16];model._wire_model_id_cache=(signature,value)
    return value


def wrap(inner,identifier):
    return HEADER.pack(MAGIC,2,0,HEADER.size,identifier,len(inner))+inner


def unwrap(packet,identifier):
    if len(packet)<HEADER.size:raise ValueError('Truncated recovery header')
    magic,version,flags,size,actual,length=HEADER.unpack(packet[:HEADER.size])
    if (magic,version,flags,size)!=(MAGIC,2,0,HEADER.size):raise ValueError('Unsupported recovery envelope')
    if actual!=identifier:raise ValueError('Receiver codec model does not match packet model id')
    if len(packet)!=HEADER.size+length:raise ValueError('Recovery payload length mismatch')
    return packet[HEADER.size:]


def compress_tiled(model,input_path,output_path,config,**kwargs):
    inner=inner_compress(model,input_path,None,config,**kwargs)
    packet=wrap(inner,model_id(model))
    if output_path is None:return packet
    Path(output_path).parent.mkdir(parents=True,exist_ok=True)
    Path(output_path).write_bytes(packet)
    return output_path


def decompress_tiled_rgb(model,input_path,**kwargs):
    packet=input_path if isinstance(input_path,bytes) else Path(input_path).read_bytes()
    return inner_decode(model,unwrap(packet,model_id(model)),**kwargs)
