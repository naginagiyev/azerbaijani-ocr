import torch
import torch.nn.functional as F

def spread(batch, low, high):
    return low + (high - low) * torch.rand(len(batch), 1, 1, 1, device=batch.device, dtype=batch.dtype)

def augment(batch, settings):
    contrast = spread(batch, *settings["contrast"])
    brightness = spread(batch, -settings["brightness"], settings["brightness"])
    batch = (batch - 0.5) * contrast + 0.5 + brightness
    blur = spread(batch, 0, settings["blur"])
    batch = batch * (1 - blur) + F.avg_pool2d(batch, 3, 1, 1) * blur
    batch = batch + torch.randn_like(batch) * spread(batch, 0, settings["noise"])
    theta = torch.zeros(len(batch), 2, 3, device=batch.device, dtype=batch.dtype)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, 0, 1] = spread(batch, -settings["shear"], settings["shear"]).flatten() * batch.shape[2] / batch.shape[3]
    theta[:, 1, 2] = spread(batch, -settings["shift"], settings["shift"]).flatten()
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    batch = F.grid_sample(batch, grid, padding_mode="border", align_corners=False)
    return batch.clamp(0, 1)
