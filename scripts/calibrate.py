import numpy as np
import torch
from compress_connect.compression import conditional_rans as rans
from compress_connect.research.sparse_symbol_wire_20261106 import CONTEXTS,collect,fit_table
Q=(12.5732421875,11.0966796875,10.064453125,9.2646484375)
STREAMS=('block','inner','value')
def read_raw(row):
    return np.load(row,allow_pickle=False)
def static_indexer(scale):
    def indexes(model, q, shape):
        unit = model.entropy_model.cpu_steps()[:, :128]
        ids = rans._scale_indexes(scale / (unit * q)).reshape(128, 1, 1)
        return np.broadcast_to(ids, (128, *shape))
    return indexes

def fit_static_tables(donors, sender, path):
    # Closed-form zero-mean Gaussian scale fit in the unquantized latent units.
    squares = np.zeros(128, dtype=np.float64)
    positions = 0
    for row in donors:
        raw = read_raw(row).astype(np.float64)
        squares += np.einsum("chw,chw->c", raw, raw)
        positions += raw.shape[1] * raw.shape[2]
    scale = np.sqrt(squares / positions).astype(np.float32)
    index = static_indexer(torch.from_numpy(scale).reshape(1, 128, 1, 1))
    counts = {key: np.zeros((CONTEXTS, 63 if key == "value" else 2), np.int64)
              for key in STREAMS}
    unit = sender.entropy_model.cpu_steps()[:, :128]
    for row in donors:
        raw = torch.from_numpy(read_raw(row))[None]
        for q in Q:
            rounded = (raw / (unit * q)).round()
            if not torch.isfinite(rounded).all() or rounded.abs().max() > 32700:
                raise ValueError("Calibration symbols exceed the deployed alphabet")
            symbols = rounded.numpy()[0].astype(np.int16)
            keep = np.any(symbols != 0, axis=(1, 2))
            keep[0] |= not keep.any()
            histograms = collect(symbols, index(sender, q, symbols.shape[-2:]), keep)
            for key in STREAMS:
                counts[key] += histograms[key]
    arrays = {"mode": "block", "static_scale": scale}
    for key, counts_for_stream in counts.items():
        arrays[key + "_cdf"], arrays[key + "_map"] = fit_table(counts_for_stream, key != "value")
    # Binding covers both the fitted vector and its CDF rows in this research asset.
    np.savez_compressed(path, **arrays)
