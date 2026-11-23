import torch
import numpy as np
from torch.utils.data import Dataset
from azocr.infer.preprocess import pad_batch

def plan_epoch(widths, weights, lines, batch_size, seed, epoch, bucket_batches=50):
    rng = np.random.default_rng([seed, epoch])
    picked = []
    for source, (source_widths, weight) in enumerate(zip(widths, weights)):
        count = min(round(lines * weight), len(source_widths))
        index = rng.choice(len(source_widths), count, replace=False)
        picked.append(np.stack([np.full(count, source), index], 1))
    picked = np.concatenate(picked)
    picked = picked[rng.permutation(len(picked))]
    line_widths = np.array([widths[source][index] for source, index in picked])
    batches, chunk = [], batch_size * bucket_batches
    for start in range(0, len(picked), chunk):
        order = start + np.argsort(line_widths[start:start + chunk], kind="stable")
        batches += [picked[order[i:i + batch_size]] for i in range(0, len(order), batch_size)]
    batches = [batch for batch in batches if len(batch) == batch_size]
    return [batches[i] for i in rng.permutation(len(batches))]

class LineBatches(Dataset):
    def __init__(self, packs, batches, stride):
        self.packs = packs
        self.batches = batches
        self.stride = stride

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, position):
        batch = self.batches[position]
        arrays, targets = [], []
        for source in np.unique(batch[:, 0]):
            index = batch[batch[:, 0] == source, 1]
            arrays += self.packs[source].read(index)
            targets += [self.packs[source].label(i) for i in index]
        images, frames = pad_batch(arrays, self.stride)
        target_sizes = torch.tensor([len(target) for target in targets])
        return torch.from_numpy(images), torch.from_numpy(frames), torch.from_numpy(np.concatenate(targets)), target_sizes
