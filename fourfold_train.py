"""Y-Net fine-tuning on the frozen four-fold phantom splits."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from fit import Assets, Noise, SEED, atomic_torch, expand, iou, objective
from worker import lease
from ynet.study import digest, read_json, write_json


EPOCHS = 100
BATCH_SIZE = 8


def configure_fp32():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Hash mismatch for {path.name}")
    return path


class FoldAssets(Assets):
    def __init__(self, inputs, manifest, device):
        operator = require_hash(inputs / "BG_455.npz", manifest["files"]["BG_455.npz"])
        self.device = device
        self.paths = [operator]
        with np.load(operator, allow_pickle=False) as data:
            self.fov = torch.as_tensor(data["fov"], device=device)
            self.refs = torch.as_tensor(data["background_voltage"][None], device=device)
            self.properties = torch.as_tensor(data["background_parameters"][None], device=device)


class Split:
    def __init__(self, arrays, assets):
        self.assets = assets
        self.case = arrays["case"]
        self.placement = arrays["placement"]
        self.compact = torch.as_tensor(arrays["voltage"], device=assets.device, dtype=torch.complex64)
        self.truth = torch.as_tensor(arrays["truth"][:, None], device=assets.device, dtype=torch.bool)
        if (self.compact.shape != (len(self.case), 2, 16, 32)
                or self.truth.shape != (len(self.case), 1, 64, 64)
                or len(set(self.case)) != len(self.case)
                or not torch.isfinite(self.compact).all()
                or not self.truth.any((1, 2, 3)).all()):
            raise ValueError("Invalid fold input tensors")

    def batch(self, indices, angles=None):
        assets = self.assets
        voltage = expand(self.compact[indices])
        groups = torch.zeros(len(indices), device=assets.device, dtype=torch.long)
        background = assets.refs[groups]
        mask = self.truth[indices]
        if angles is not None:
            for angle in (1, 2, 3):
                selected = np.flatnonzero(angles == angle)
                if len(selected):
                    shift = -8 * angle
                    voltage[selected] = voltage[selected].roll((shift, shift), (-2, -1))
                    background[selected] = background[selected].roll((shift, shift), (-2, -1))
                    mask[selected] = mask[selected].rot90(-angle, (-2, -1))
        return voltage, background, assets.properties[groups], groups, mask


@torch.inference_mode()
def predict(model, split, indices):
    model.eval()
    scores, masks = [], []
    for start in range(0, len(indices), BATCH_SIZE):
        v, b, bg, g, truth = split.batch(indices[start:start+BATCH_SIZE])
        logits, _ = model(v, b, bg, g)
        if not torch.isfinite(logits).all() or logits.dtype != torch.float32:
            raise ValueError("Evaluation logits are invalid")
        values, prediction = iou(logits, truth, split.assets.fov)
        scores.extend(values.cpu().tolist())
        masks.append(prediction.cpu().numpy())
    return np.array(scores), np.concatenate(masks)


def output_for(root, arm, fold):
    return root / "runs" / arm / f"fold_{fold:02d}"


def train(root, weights, arm, fold):
    device = torch.device("cuda:0")
    configure_fp32()
    torch.manual_seed(SEED)
    input_dir = root / "inputs"
    manifest = read_json(input_dir / "manifest.json")
    if manifest["seed"] != SEED:
        raise ValueError("Fold input seed differs from training seed")
    name = f"fold_{fold:02d}.npz"
    fold_path = require_hash(input_dir / name, manifest["files"][name])
    noise_path = require_hash(input_dir / "noise.npz", manifest["files"]["noise.npz"])
    weight_name = f"{arm}_pretrained.pt"
    weight_sha = manifest["weights"][weight_name]
    checkpoint = require_hash(weights / weight_name, weight_sha)
    identity = dict(model=arm, fold=fold, seed=SEED, updates=400, epochs=EPOCHS, batch=BATCH_SIZE,
                    precision="FP32", threshold=0.5, lr=3e-5, optimizer="AdamW", betas=[.9, .999],
                    eps=1e-8, weight_decay=1e-4, max_grad_norm=5.0, code=digest(Path(__file__)),
                    files={key: manifest["files"][key] for key in (name, "BG_455.npz", "noise.npz")},
                    pretrain_sha256=weight_sha)
    output = output_for(root, arm, fold)
    output.mkdir(parents=True, exist_ok=True)
    completed, best_path, last = (output / key for key in ("complete.json", "best.pt", "last.pt"))
    if completed.exists():
        receipt = read_json(completed)
        if receipt["identity"] != identity:
            raise ValueError(f"Completed run identity changed for {arm} fold {fold}")
        require_hash(best_path, receipt["checkpoint_sha256"])
        return
    assets = FoldAssets(input_dir, manifest, device)
    with np.load(fold_path, allow_pickle=False) as archive:
        training, validation = [
            Split({key: archive[f"{part}_{key}"] for key in ("case", "placement", "voltage", "truth")}, assets)
            for part in ("train", "val")
        ]
    val_ids = np.flatnonzero(validation.placement)
    if (len(training.case), np.count_nonzero(training.placement), len(validation.case), len(val_ids)) != (30, 20, 15, 10):
        raise ValueError("Expected 20+10 training and 10+5 validation cases")
    if set(training.case) & set(validation.case):
        raise ValueError("Training and validation overlap")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["identity"]["arm"] != arm or state["identity"]["epochs"] != 300
            or state["identity"]["development"]["noise_sha256"] != manifest["files"]["noise.npz"]
            or state["identity"]["development"]["operators"]["455"] != manifest["files"]["BG_455.npz"]):
        raise ValueError("Checkpoint and fold assets diverge from pretraining")
    norm = state["norm"]
    model = assets.make_model(arm, norm)
    model.load_state_dict(state["model"], strict=True)
    del state
    if any(not p.requires_grad or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Expected all trainable FP32 weights")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, betas=(.9, .999), eps=1e-8,
                                  weight_decay=1e-4, foreach=False, fused=False)
    noise = Noise(noise_path, device)
    history, best = [], {"epoch": 0, "iou": -1.0}
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resume identity has changed")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        if best["epoch"] == len(history):
            atomic_torch(best_path, dict(identity=identity, norm=norm, model=state["model"], best=best))
        del state
    for epoch in range(len(history) + 1, EPOCHS + 1):
        start = time.monotonic()
        torch.manual_seed(SEED + 1000 * fold + epoch)
        rng = np.random.default_rng([SEED, 2, fold, epoch])
        shuffled = rng.permutation(len(training.case))
        angles = rng.integers(0, 4, size=len(shuffled))
        noise_rng = torch.Generator(device=device).manual_seed(SEED + 1000 * fold + epoch)
        model.train()
        losses = []
        for start_batch in range(0, len(shuffled), BATCH_SIZE):
            batch_slice = slice(start_batch, start_batch+BATCH_SIZE)
            ids = shuffled[batch_slice]
            v, b, bg, g, y = training.batch(ids, angles[batch_slice])
            simulated = np.flatnonzero(training.placement[ids] == 0)
            if len(simulated):
                v[simulated] = noise.add(v[simulated], b[simulated], rng=noise_rng)
            optimizer.zero_grad(set_to_none=True)
            logits, field = model(v, b, bg, g)
            loss = objective(logits, field, y.float(), bg, None, assets.fov, 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        scores, _ = predict(model, validation, val_ids)
        value = float(scores.mean())
        improved = value > best["iou"]
        if improved:
            best = dict(epoch=epoch, iou=value)
        record = dict(epoch=epoch, updates=epoch * len(losses), loss=float(torch.stack(losses).mean()),
                      val_iou=value, seconds=round(time.monotonic()-start, 3))
        history.append(record)
        if improved or epoch % 10 == 0:
            snapshot = dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            history=history, best=best)
            atomic_torch(last, snapshot)
            if improved:
                atomic_torch(best_path, dict(identity=identity, norm=norm, model=snapshot["model"], best=best))
            write_json(output / "history.json", history)
        write_json(output / "progress.json", dict(**record, pid=os.getpid(), model=arm, fold=fold, best=best,
                                                  gpu=torch.cuda.get_device_name(device)))
        if epoch == 1 or epoch % 10 == 0:
            print(f"{arm} fold {fold} {record}", flush=True)
    if [row["updates"] for row in history] != list(range(4, 401, 4)):
        raise ValueError("Expected 400 optimization updates")
    selected = max(history, key=lambda row: row["val_iou"])
    best_state = torch.load(best_path, map_location="cpu", weights_only=True)
    if best_state["best"] != best or best != dict(epoch=selected["epoch"], iou=selected["val_iou"]):
        raise ValueError("Best checkpoint does not match validation history")
    write_json(completed, dict(status="PASS", identity=identity, best=best,
                               checkpoint_sha256=digest(best_path), gpu=torch.cuda.get_device_name(device),
                               n_real_train=20, n_sim_train=10, n_real_val=10))


def run_queue(root, weights, lock, tasks):
    receipt = root / "queue.json"
    status = dict(pid=os.getpid(), host=os.environ.get("COMPUTERNAME"), tasks=tasks)
    done = []
    try:
        with lease(lock, wait=True):
            for task in tasks:
                status.update(current=task, completed=done)
                write_json(receipt, dict(**status, status="RUNNING"))
                arm, fold = task.split(":")
                train(root, weights, arm, int(fold))
                done.append(task)
            write_json(receipt, dict(**status, status="PASS"))
    except Exception as error:
        write_json(receipt, dict(**status, status="FAIL", error=str(error)))
        raise


def launch(root, weights, lock, tasks):
    root.mkdir(parents=True, exist_ok=True)
    lock.parent.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "work",
            str(root), str(weights), str(lock), *tasks]
    with lease(lock), (root / "queue.log").open("ab") as log:
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        kwargs = dict(stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            process = subprocess.Popen(args, **kwargs, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB)
        except PermissionError:
            process = subprocess.Popen(args, **kwargs, creationflags=flags)
        write_json(root / "queue.json", dict(status="STARTING", pid=process.pid, tasks=tasks))
    print(process.pid, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("work", "launch"))
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("tasks", choices=[f"full:{i}" for i in range(1, 5)], nargs="+")
    args = parser.parse_args()
    action = launch if args.mode == "launch" else run_queue
    action(args.root.resolve(), args.weights.resolve(), args.lock.resolve(), args.tasks)


if __name__ == "__main__":
    main()
