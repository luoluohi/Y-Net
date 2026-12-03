"""Pretraining and scoring for Y-Net."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ynet.model import YNet, build_model, measurement_features, objective, projection_maps
from ynet.study import INDEPENDENT, THRESHOLD, digest, read_json, save_npz, write_json

MAIN = ("full",)
ABLATIONS = ("no_projection", "shuffled_projection", "single_0", "single_1", "single_2",
             "full_noaug", "no_context", "half_even")
ARMS = MAIN + ABLATIONS
SEED = 20261117
BATCH = 24


def atomic_torch(path, state):
    pending = path.with_suffix(".next")
    torch.save(state, pending)
    pending.replace(path)


def expand(v):
    return torch.cat((v, -v), dim=-2)


def adjacent(v):
    return v - v.roll(-1, -1)


def integrate(delta):
    delta = delta - delta.mean(-1, keepdim=True)
    potential = -torch.cat((torch.zeros_like(delta[..., :1]), delta[..., :-1].cumsum(-1)), dim=-1)
    drive = torch.arange(16, device=delta.device)
    return potential - potential[..., drive, drive + 16, None]


class Noise:
    """Correlated measurement noise estimated from repeated empty-tank frames."""

    def __init__(self, filename, device):
        with np.load(filename, allow_pickle=False) as z:
            self.low_rank = torch.as_tensor(z['modes'], device=device, dtype=torch.float32)
            self.diagonal = torch.as_tensor(z['diagonal'], device=device, dtype=torch.float32)

    def sample(self, n, rng=None):
        device = self.low_rank.device
        correlated = torch.einsum('nfk,fkrij->nfrij', torch.randn(n, 2, 3, device=device, generator=rng), self.low_rank)
        combined = correlated + torch.randn((n, *self.diagonal.shape), device=device, generator=rng) * self.diagonal
        return torch.complex(combined[:, :, 0], combined[:, :, 1])

    def add(self, v, b, force=None, rng=None):
        n = len(v)
        device = v.device
        if force is None:
            choice = torch.rand(n, device=device, generator=rng)
            amp = torch.where(choice < .25, 0., torch.where(choice < .85, 1., .5 + torch.rand(n, device=device, generator=rng)))
        else:
            amp = torch.full((n,), force, device=device)
        sample = self.sample(n, rng)
        bg = adjacent(b)[..., :16, :]
        error = .5 * (sample[..., :16, :] + sample[..., 16:, :]) * bg
        return v + expand(integrate(error)) * amp[:, None, None, None]


class GroupProjection(nn.Module):
    def __init__(self, maps, fov):
        super().__init__()
        self.register_buffer('maps', torch.stack(maps), persistent=False)
        self.register_buffer('fov', fov, persistent=False)
        self.register_buffer('independent', torch.as_tensor(INDEPENDENT, device=fov.device), persistent=False)

    def forward(self, relative, groups):
        data = relative[..., self.independent]
        output = torch.empty((len(data), 12, 64, 64), device=data.device, dtype=data.real.dtype)
        for rank, weights in enumerate(self.maps):
            rows = torch.where(groups == rank)[0]
            if rows.numel():
                z = torch.einsum('bfm,kfmp->bkfp', data.index_select(0, rows), weights)
                image = torch.cat((z.real, z.imag), 2).reshape(-1, 12, 64, 64)
                output[rows] = image.asinh() * self.fov
        return output


class MultiBackgroundYNet(YNet):
    """Y-Net that selects the matching background operator per sample."""

    def __init__(self, arm, norm, fov, projector):
        super().__init__('no_projection', norm, fov, None)
        self.arm = arm
        self.project = projector if arm != 'no_projection' else None

    def forward(self, v, b, bg, groups):
        x, d = self.features(v, b)
        image = (self.project(d, groups) if self.project is not None
                 else x.new_zeros((len(x), 12, 64, 64)))
        a = self.e0(image.contiguous(memory_format=torch.channels_last))
        b1 = self.e1(F.avg_pool2d(a, 2))
        c = self.e2(F.avg_pool2d(b1, 2))
        context = (c.new_zeros((len(x), 16, 16, 16)) if self.arm == 'no_context'
                   else self.context(x).reshape(-1, 16, 16, 16))
        c = self.fuse(torch.cat((c, context), 1))
        up = lambda src, dst: F.interpolate(src, dst.size()[-2:], mode='bilinear', align_corners=False)
        d1 = self.d1(torch.cat((up(c, b1), b1), 1))
        result = self.head(self.d0(torch.cat((up(d1, a), a), 1))).float()
        return result[:, :1], result[:, 1:]


class Assets:
    """Background operators, field-of-view mask and digest manifest."""

    def __init__(self, folder, device):
        self.device = device
        self.folder = Path(folder)
        self.manifest = read_json(self.folder / 'development.json')
        self.levels = tuple(sorted(map(int, self.manifest['operators'])))
        self.paths = []
        refs = []
        parameters = []
        fov = None
        for sigma in self.levels:
            path = self.folder / f'BG_{sigma}.npz'
            self.paths.append(path)
            if digest(path) != self.manifest['operators'][str(sigma)]:
                raise ValueError(f'The {sigma} operator hash changed')
            with np.load(path, allow_pickle=False) as z:
                refs.append(z['background_voltage'])
                parameters.append(z['background_parameters'])
                if fov is None:
                    fov = z['fov']
                elif not np.array_equal(fov, z['fov']):
                    raise ValueError('Operator fields of view disagree')
        self.fov = torch.as_tensor(fov, device=device)
        self.refs = torch.as_tensor(np.stack(refs), device=device)
        self.properties = torch.as_tensor(np.stack(parameters), device=device, dtype=torch.float32)

    def make_model(self, arm, norm):
        fov = self.fov.cpu().numpy()
        if len(self.paths) == 1:
            model = build_model(arm, norm, self.paths[0], self.device)
            return nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
        maps = [projection_maps(str(path), str(self.device)) for path in self.paths]
        projector = GroupProjection(maps, self.fov)
        projection_maps.cache_clear()
        model = MultiBackgroundYNet(arm, norm, fov, projector)
        return nn.utils.convert_conv2d_weight_memory_format(model.to(device=self.device), torch.channels_last)


class Dataset:
    def __init__(self, source, assets, expected):
        if digest(source) != expected:
            raise ValueError(f'Changed archive {source.name}')
        self.assets = assets
        device = assets.device
        with np.load(source, allow_pickle=False) as z:
            self.case = z['case']
            self.split = z['split']
            self.orbit = z['orbit']
            self.sigma = z['sigma']
            self.rotations = z['rotations']
            self.compact = torch.as_tensor(z['voltage'], device=device)
            self.group = torch.as_tensor(np.searchsorted(assets.levels, self.sigma), device=device)
            self.truth = torch.as_tensor(np.unpackbits(z['mask'], axis=-1).reshape(-1, 1, 64, 64),
                                         device=device, dtype=torch.bool)
            self.target = torch.as_tensor(z['target'], device=device, dtype=torch.float32)
        if (not np.isin(self.sigma, assets.levels).all() or self.compact.shape[1:] != (2, 16, 32)
                or (~self.truth.any((1, 2, 3))).any()):
            raise ValueError('Simulated tensor schema or material labels differ from the contract')

    def batch(self, indices, angles=None):
        group = self.group[indices]
        background = self.assets.refs[group]
        v = expand(self.compact[indices])
        y = self.truth[indices]
        if angles is not None:
            for angle in (1, 2, 3):
                selected = np.flatnonzero(angles == angle)
                if len(selected):
                    shift = -8 * angle
                    v[selected] = v[selected].roll((shift, shift), (-2, -1))
                    background[selected] = background[selected].roll((shift, shift), (-2, -1))
                    y[selected] = y[selected].rot90(-angle, (-2, -1))
        return v, background, self.assets.properties[group], group, y, self.target[indices]


def iou(logits, truth, fov):
    prediction = (logits.sigmoid() >= THRESHOLD) & fov
    result = (prediction & truth).sum((1, 2, 3)).double() / (prediction | truth).sum((1, 2, 3)).clamp_min(1)
    return result, prediction[:, 0]


@torch.inference_mode()
def evaluate(model, data, indices, noise=None, stress=0.):
    model.eval()
    scores, pred = [], []
    rng = torch.Generator(device=data.assets.device).manual_seed(SEED + 2)
    for ids in np.array_split(indices, max(1, (len(indices) + 31) // 32)):
        v, b, bg, g, y, _ = data.batch(ids)
        if stress:
            v = noise.add(v, b, force=stress, rng=rng)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(v, b, bg, g)
        r, p = iou(logits, y, data.assets.fov)
        scores.append(r.cpu().numpy())
        pred.append(p.cpu().numpy())
    return np.concatenate(scores), np.concatenate(pred)


def normalize(data, ids):
    from ynet.study import VALID
    mask = torch.as_tensor(VALID, device=data.assets.device)
    features = []
    with torch.no_grad():
        for part in np.array_split(ids, max(1, (len(ids) + 255) // 256)):
            v, b, _, _, _, _ = data.batch(part)
            ynet_input, _ = measurement_features(v, b, mask)
            features.append(ynet_input)
        x = torch.cat(features)
        std, mean = torch.std_mean(x, dim=(0,), keepdim=True, correction=0)
        return {'ynet': (mean, std.clamp_min(1e-8))}


def load(run, assets):
    state = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    model = assets.make_model(state['identity']['arm'], state['norm'])
    model.load_state_dict(state['model'])
    return model


def train(arm, folder, output, epochs, seed):
    device = torch.device('cuda:0')
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assets = Assets(folder, device)
    identity = dict(arm=arm, seed=seed, epochs=epochs, batch=BATCH, development=assets.manifest,
                    code_sha256=digest(Path(__file__)), schedule='AdamW 4e-4, validate each epoch')
    completed = output / 'complete.json'
    if completed.exists():
        receipt = read_json(completed)
        if receipt['identity'] != identity or digest(output / 'best.pt') != receipt['checkpoint_sha256']:
            raise ValueError('Completed training receipt does not match the requested run')
        return
    output.mkdir(exist_ok=True, parents=True)
    data = Dataset(folder / 'development.npz', assets, assets.manifest['sha256'])
    train_ids = np.flatnonzero(data.split == 'train')
    val_ids = np.flatnonzero(data.split == 'val')
    if np.any(data.split == 'test') or not train_ids.size or not val_ids.size:
        raise ValueError('Development contains test inputs, or has no training or validation cases')
    if digest(folder / 'noise.npz') != assets.manifest['noise_sha256']:
        raise ValueError('Noise bank changed')
    noise = Noise(folder / 'noise.npz', device)
    norm = normalize(data, train_ids)
    model = assets.make_model(arm, norm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=8, min_lr=5e-6)
    history = []
    best = dict(epoch=0, iou=-1.)
    last = output / 'last.pt'
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if state['identity'] != identity:
            raise ValueError('Resume configuration has changed')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        history, best = state['history'], state['best']
        if best['epoch'] == len(history) and not (output / 'best.pt').exists():
            atomic_torch(output / 'best.pt', dict(model=state['model'], identity=identity, norm=norm, best=best))
    for epoch in range(len(history) + 1, epochs + 1):
        start = time.monotonic()
        torch.manual_seed(seed * 1000 + epoch)
        rng = np.random.default_rng([seed, epoch])
        noise_rng = torch.Generator(device=device).manual_seed(seed * 1000 + epoch + 12345)
        model.train()
        shuffled = rng.permutation(train_ids)
        choices = rng.random((len(shuffled), 4))
        angles = (np.zeros(len(shuffled), int) if arm == 'full_noaug'
                  else np.where(data.rotations[shuffled], choices, -1).argmax(1))
        losses = []
        for first in range(0, len(shuffled), BATCH):
            idx = slice(first, first + BATCH)
            v, b, bg, g, y, material = data.batch(shuffled[idx], angles[idx])
            v = noise.add(v, b, rng=noise_rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits, field = model(v, b, bg, g)
                loss = objective(logits, field, y.float(), bg, material, assets.fov, 0.)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        scores, _ = evaluate(model, data, val_ids)
        value = float(scores.mean())
        schedule.step(value)
        if value > best['iou']:
            best = dict(epoch=epoch, iou=value)
            atomic_torch(output / 'best.pt', dict(model=model.state_dict(), identity=identity, norm=norm, best=best))
        record = dict(epoch=epoch, train_loss=float(torch.stack(losses).mean()), val_iou=value,
                      seconds=round(time.monotonic() - start, 3), lr=optimizer.param_groups[0]['lr'])
        history.append(record)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            atomic_torch(last, dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                    schedule=schedule.state_dict(), history=history, best=best))
            write_json(output / 'history.json', history)
        write_json(output / 'progress.json', dict(status='RUNNING', arm=arm, epochs=epochs, best=best,
                                                  gpu=torch.cuda.get_device_name(device), **record))
        print(arm, record, flush=True)
    write_json(completed, dict(status='PASS', identity=identity, best=best,
                               checkpoint_sha256=digest(output / 'best.pt'),
                               gpu=torch.cuda.get_device_name(device),
                               n_train=len(train_ids), n_val=len(val_ids)))


def score(folder, run):
    assets = Assets(folder, torch.device('cuda:0'))
    record = read_json(run / 'complete.json')
    if digest(run / 'best.pt') != record['checkpoint_sha256'] or record['identity']['development'] != assets.manifest:
        raise ValueError('Wrong or unsealed weights')
    model = load(run, assets)
    data = Dataset(folder / 'test.npz', assets, read_json(folder / 'test.json')['sha256'])
    if (data.split != 'test').any():
        raise ValueError('Non-test entries in the frozen test archive')
    noise = Noise(folder / 'noise.npz', assets.device)
    torch.manual_seed(SEED)
    idx = np.arange(len(data.case))
    normal, near_mask = evaluate(model, data, idx)
    stress, stress_mask = evaluate(model, data, idx, noise, 2.)
    save_npz(run / 'test_predictions.npz', case=data.case, orbit=data.orbit, iou=normal, stress_iou=stress,
             masks=np.packbits(near_mask.reshape(-1, 4096), axis=-1),
             stress_masks=np.packbits(stress_mask.reshape(-1, 4096), axis=-1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'score'))
    parser.add_argument('inputs', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--arm', choices=ARMS, default='full')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    if args.mode == 'train':
        train(args.arm, args.inputs, args.run, args.epochs, args.seed)
    else:
        score(args.inputs, args.run)


if __name__ == '__main__':
    main()
