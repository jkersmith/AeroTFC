import math,torch
from torch.utils.data import Sampler
class EpochBatches(Sampler):
    def __init__(self, length, seed, batch):
        self.length, self.seed, self.batch = length, seed, batch
        self.epoch, self.skip_batches = 0, 0

    def __len__(self): return math.ceil(self.length/self.batch)

    def __iter__(self):
        order = torch.randperm(self.length, generator=torch.Generator().manual_seed(self.seed+1009*self.epoch)).tolist()
        for start in range(self.skip_batches*self.batch, self.length, self.batch):
            yield [(self.epoch, i) for i in order[start:start+self.batch]]
