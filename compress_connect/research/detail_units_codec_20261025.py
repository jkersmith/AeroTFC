"""Shared per-channel quantization units for the reserved detail subspace.

The real rANS coder already asks effective_quant_steps and decode_parameters
at both endpoints. This subclass supplies the same learned detail units and
prior calibration to training, encoding and decoding. No per-image side input.
"""
from pathlib import Path
import math
import torch
from torch import nn
from compress_connect.models.entropy_model import TaskHyperpriorEntropyModel,GaussianEntropyModel
from compress_connect.research.capacity_split_codec_20261024 import make_capacity_codec


class TaskStepGaussian(GaussianEntropyModel):
    """Hard forward with an LSQ-style step derivative, plus the existing rate surrogate."""
    def forward(self,y,scales,means=None,quant_steps=None,**kwargs):
        reconstructed,likelihood=super().forward(y,scales,means,quant_steps,**kwargs)
        if self.training and torch.is_grad_enabled() and kwargs.get('ste_reconstruction',False):
            if kwargs.get('universal_dither',False) or kwargs.get('mean_centered_quantization',False):
                raise ValueError('This step-gradient path requires the ordinary absolute lattice')
            with torch.autocast(device_type=y.device.type,enabled=False):
                steps=torch.ones_like(y,dtype=torch.float32) if quant_steps is None else quant_steps.float().expand_as(y)
                scaled=y.float()/steps
                hard=scaled+(torch.round(scaled)-scaled).detach()
                reconstructed=hard*steps
        return reconstructed,likelihood


class DetailUnitEntropy(TaskHyperpriorEntropyModel):
    def detail_units(self):return self.detail_log_unit.float().exp().clamp(1e-4,1.)

    def effective_quant_steps(self,spatial_steps=None):
        steps=super().effective_quant_steps(spatial_steps)
        units=torch.cat((steps.new_ones(128),self.detail_units())).reshape(1,192,1,1)
        return steps*units

    def decode_parameters(self,z_hat,target_size):
        scales,means=super().decode_parameters(z_hat,target_size)
        factor=self.detail_prior_scale.reshape(1,64,1,1)
        bias=self.detail_prior_bias.reshape(1,64,1,1)
        return (torch.cat((scales[:,:128],scales[:,128:]*factor),1),
                torch.cat((means[:,:128],means[:,128:]*factor+bias),1))

    def project_detail_units_(self):
        with torch.no_grad():self.detail_log_unit.clamp_(math.log(1e-4),0.)


def install_detail_units(model):
    entropy=model.entropy_model
    if not isinstance(entropy,DetailUnitEntropy):
        if type(entropy) is not TaskHyperpriorEntropyModel:raise TypeError(type(entropy))
        entropy.__class__=DetailUnitEntropy
        device=next(entropy.parameters()).device
        entropy.register_parameter('detail_log_unit',nn.Parameter(torch.zeros(64,device=device)))
        entropy.register_buffer('detail_prior_scale',torch.ones(64,device=device))
        entropy.register_buffer('detail_prior_bias',torch.zeros(64,device=device))
        entropy.gaussian_conditional.__class__=TaskStepGaussian
    model.detail_unit_scheme='reserved64-relative-v1'
    return model


def make_detail_units_codec(device='cpu',checkpoint=None,seed=42):
    model,config=make_capacity_codec('partitioned',device='cpu',seed=seed)
    install_detail_units(model)
    config['detail_units']=dict(scheme='reserved64-relative-v1',base_channels=128,detail_channels=64,
        unit_min=1e-4,unit_max=1.,units_shared_via_checkpoint=True)
    if checkpoint is not None:
        state=torch.load(Path(checkpoint),map_location='cpu',weights_only=False)
        if state.get('detail_unit_scheme')!='reserved64-relative-v1':raise ValueError('Missing matching feature units')
        model.load_state_dict(state['codec_state'],strict=True)
    return model.to(device),config
