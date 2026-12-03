"""Y-Net: dual-branch fusion for the opposite-drive, adjacent-sense protocol."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ynet.study import INDEPENDENT, RIDGES, VALID

# Configurations evaluated in the paper. "full" is the released model.
YNET_ARMS = ("full", "no_projection", "shuffled_projection",
             "single_0", "single_1", "single_2",
             "full_noaug", "no_context", "half_even")


def measurement_features(voltage, background, valid):
    # Ground both measurements at the known return terminal. Differential
    # voltage is computed exactly once from each terminal-potential table.
    index = torch.arange(32, device=voltage.device)
    voltage = voltage - voltage[:, :, index, (index + 16) % 32, None]
    background = background - background[:, :, index, (index + 16) % 32, None]
    v = voltage - torch.roll(voltage, -1, -1)
    b = background - torch.roll(background, -1, -1)
    b_rms_sq = b[:, :, valid].abs().square().mean(-1, keepdim=True)[..., None]
    relative = (v - b) * b.conj() / (b.abs().square() + .0001 * b_rms_sq) * valid
    ynet_features = torch.cat((v.real, v.imag, b.real, b.imag, relative.real, relative.imag), 1) * valid
    return ynet_features[:, :, :16], relative


@torch.no_grad()
def fit_normalization(voltage, refs, groups):
    valid = torch.as_tensor(VALID, device=voltage.device)
    features = []
    for i in range(0, len(voltage), 256):
        part = slice(i, i + 256)
        x, _ = measurement_features(voltage[part], refs[groups[part]], valid)
        features.append(x)
    x = torch.cat(features, 0)
    std, mean = torch.std_mean(x, dim=(0,), keepdim=True, correction=0)
    return mean, std.clamp_min(1e-8)


def orbit_permutation(fov):
    raster = np.arange(4096).reshape(64, 64)
    rotate = np.stack([np.rot90(raster, k).ravel() for k in range(4)])
    pixels = np.flatnonzero(fov.ravel())
    anchors = pixels[pixels == np.min(rotate[:, pixels], 0)]
    orbits = rotate[:, anchors].T
    assert np.array_equal(np.sort(orbits.ravel()), pixels)
    rng = np.random.default_rng(20261111)
    p = raster.ravel().copy()
    p[orbits] = orbits[rng.permutation(len(orbits))]
    assert all(np.array_equal(p[r], r[p]) for r in rotate)
    return p


@lru_cache(maxsize=4)
def projection_maps(operator_path, device):
    with np.load(operator_path, allow_pickle=False) as asset:
        j = torch.from_numpy(asset["jacobian"]).to(device=device, dtype=torch.complex128)
    gram = j @ j.mH
    strength = gram.diagonal(dim1=-2, dim2=-1).real.mean(-1)
    eye = torch.eye(j.shape[-2], dtype=j.dtype, device=j.device)
    lifts = []
    for lam in RIDGES:
        # P = J^H (JJ^H + lambda I)^-1, assembled once in complex double precision.
        normal = gram + lam * strength[:, None, None] * eye
        lifts.append(torch.linalg.solve(normal, j).conj().to(torch.complex64))
    return torch.stack(lifts)


class Inputs(nn.Module):
    def __init__(self, norm, fov):
        super().__init__()
        self.register_buffer("valid", torch.as_tensor(VALID), persistent=False)
        self.register_buffer("independent", torch.as_tensor(INDEPENDENT), persistent=False)
        self.register_buffer("fov", torch.as_tensor(fov, dtype=torch.float32)[None, None])
        mean, std = norm if isinstance(norm, tuple) else (norm["ynet"][0], norm["ynet"][1])
        self.register_buffer("ynet_mean", mean)
        self.register_buffer("ynet_std", std)

    def features(self, voltage, background):
        x, d = measurement_features(voltage, background, self.valid)
        return (x - self.ynet_mean) / self.ynet_std, d


class Ridge(nn.Module):
    def __init__(self, maps, fov, bands=None, shuffled=False):
        super().__init__()
        bank = maps if bands is None else maps[list(bands)]
        self.register_buffer("maps", bank, persistent=False)
        if shuffled:
            self.register_buffer("permute", torch.from_numpy(orbit_permutation(fov)), persistent=False)
        else:
            self.permute = None

    def forward(self, delta):
        z = torch.einsum("bfm,kfmp->bkfp", delta, self.maps)
        if self.permute is not None:
            z = z[..., self.permute]
        x = torch.cat((z.real, z.imag), 2).reshape(len(delta), -1, 64, 64)
        if self.maps.shape[0] == 1:
            x = x.repeat(1, 3, 1, 1)
        return x


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())


class YNet(Inputs):
    """Projection branch, voltage-context branch and a shared decoder.

    The decoder emits one geometry logit at 64x64 plus four auxiliary
    electrical-property channels evaluated at both frequencies.
    """

    def __init__(self, arm, norm, fov, maps):
        super().__init__(norm, fov)
        if arm not in YNET_ARMS:
            raise ValueError(f"Unknown Y-Net configuration {arm}")
        self.arm = arm
        band = int(arm[-1]) if arm in ("single_0", "single_1", "single_2") else None
        self.project = None if arm == "no_projection" else Ridge(
            maps, fov, None if band is None else [band], shuffled=arm == "shuffled_projection")
        self.e0, self.e1, self.e2 = block(12, 24), block(24, 48), block(48, 96)
        self.context = nn.Sequential(nn.Flatten(), nn.Linear(12*16*32, 512), nn.LayerNorm(512),
                                     nn.SiLU(), nn.Linear(512, 16*16*16))
        self.fuse, self.d1, self.d0 = block(112, 96), block(144, 48), block(72, 24)
        self.head = nn.Conv2d(24, 5, 1)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([-2., .69, .69, 4.34, 4.34]))

    def forward(self, v, b, bg, groups):
        if self.arm == "half_even":
            v = (v + torch.roll(v, (16, 16), (-2, -1))) * .5
            b = (b + torch.roll(b, (16, 16), (-2, -1))) * .5
        x, d = self.features(v, b)
        image = (self.project(d[..., self.independent]).asinh() * self.fov if self.project is not None
                 else x.new_zeros((len(x), 12, 64, 64)))
        a = self.e0(image)
        b1 = self.e1(F.avg_pool2d(a, 2))
        c = self.e2(F.avg_pool2d(b1, 2))
        context = (c.new_zeros((len(x), 16, 16, 16)) if self.arm == "no_context"
                   else self.context(x).reshape(-1, 16, 16, 16))
        c = self.fuse(torch.cat((c, context), 1))
        up = lambda src, dst: F.interpolate(src, dst.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat((up(c, b1), b1), 1))
        result = self.head(self.d0(torch.cat((up(d1, a), a), 1))).float()
        return result[:, :1], result[:, 1:]


def build_model(arm, norm, operator_path, device):
    with np.load(operator_path, allow_pickle=False) as asset:
        fov = asset["fov"]
    maps = None if arm == "no_projection" else projection_maps(str(operator_path), str(device))
    return YNet(arm, norm, fov, maps).to(device)


def material_coordinates(values, background):
    # A unit-scale log1p coordinate supports exact zero conductivity.
    return torch.cat((torch.log1p(values[:, :2] / background[:, :2]), values[:, 2:].log()), 1)


def objective(logits, fields, mask, bg, target, fov, material_weight):
    probability = logits.sigmoid() * fov
    bce = (F.binary_cross_entropy_with_logits(logits, mask, reduction="none") * fov).sum()
    bce = bce / (fov.sum() * len(mask))
    dice = 1 - ((2 * (probability * mask).sum((1, 2, 3)) + 1)
                / (probability.sum((1, 2, 3)) + mask.sum((1, 2, 3)) + 1)).mean()
    if material_weight == 0:
        return bce + dice
    truth = torch.where(mask.bool(), material_coordinates(target, bg)[:, :, None, None],
                        material_coordinates(bg, bg)[:, :, None, None])
    err = F.smooth_l1_loss(fields, truth, reduction="none", beta=.2)
    fg, outside = mask * fov, (1 - mask) * fov
    material = .5 * ((err * fg).sum((1, 2, 3)) / (4 * fg.sum((1, 2, 3))).clamp_min(1)
                     + (err * outside).sum((1, 2, 3)) / (4 * outside.sum((1, 2, 3))).clamp_min(1)).mean()
    return bce + dice + material_weight * material
