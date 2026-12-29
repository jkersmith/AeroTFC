"""Encode or independently decode AeroTFC with the calibrated static scale vector."""

import argparse
from pathlib import Path
import secrets
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from compress_connect.compression import conditional_rans
from scripts import baseline_e28_seb1_4x4_v1 as baseline

DEFAULT = baseline.ROOT/'configs/aerotfc_static_deployment.json'


class StaticProfile:
    def __init__(self, path=DEFAULT):
        self.config = baseline.read_json(path)
        root = Path(path).resolve().parent
        self.manifest = baseline.read_json(root/self.config['frozen_baseline'])
        spec = self.manifest['endpoints']
        spec['directory'] = str(root/spec['directory'])
        self.config['table']['path'] = str(root/self.config['table']['path'])
        self.table_path = baseline.verify_asset(self.config['table'])
        self.tables = baseline.SparseTables(self.table_path)
        if self.tables.magic != b'SEB1' or self.config['wire'] != 'SEB1' or self.config['block_size'] != 4:
            raise ValueError('The static profile requires the SEB1 4x4 wire.')
        with np.load(self.table_path, allow_pickle=False) as data:
            values = data['static_scale']
        if values.shape != (128,) or values.dtype != np.float32 or not (np.isfinite(values) & (values >= 0)).all():
            raise ValueError('Expected 128 finite, nonnegative FP32 scales.')
        self.scales = torch.from_numpy(values).reshape(1, 128, 1, 1)
        self.q = baseline.canonical_q(self.config['default_q'])

    def indexes(self, model, q, shape):
        steps = model.entropy_model.cpu_steps()[:, :128] * q
        ids = conditional_rans._scale_indexes(self.scales/steps).reshape(128, 1, 1)
        return np.broadcast_to(ids, (128, *shape))

    def receive(self, model, packet):
        symbols, info = self.tables.decode(model, packet, self.indexes)
        steps = model.entropy_model.cpu_steps()[:, :128] * baseline.canonical_q(info['q'])
        features = baseline.pad_base(torch.from_numpy(symbols).float()[None] * steps)
        return symbols, features, info
