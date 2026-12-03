"""Run one forward pass with the released checkpoint.

The script builds the Y-Net model from the distributed sensitivity operator,
loads the pretrained weights and reports the predicted target mask for a
synthetic pair of measurement tables. It is a smoke test, not a reconstruction:
the voltages below are random, so the mask is expected to be empty.
"""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fit import Assets, expand  # noqa: E402
from ynet.study import THRESHOLD  # noqa: E402


def main():
    # CUDA is not required for a single forward pass, but the released weights
    # were trained with tf32 disabled and channel-last convolution weights.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assets = Assets(ROOT / "assets", device)

    state = torch.load(ROOT / "weights" / "full_pretrained.pt", map_location="cpu", weights_only=True)
    model = assets.make_model("full", state["norm"])
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    print(f"loaded checkpoint, best validation IoU {state['best']['iou']:.4f} "
          f"at epoch {state['best']['epoch']}")

    batch = 4
    with np.load(ROOT / "assets" / "BG_455.npz", allow_pickle=False) as archive:
        reference = torch.as_tensor(archive["background_voltage"])[None].to(device)
        properties = torch.as_tensor(archive["background_parameters"], dtype=torch.float32)[None].to(device)

    rng = np.random.default_rng(0)
    noise = rng.normal(size=(batch, 2, 16, 32)) + 1j * rng.normal(size=(batch, 2, 16, 32))
    compact = torch.as_tensor(noise * 1e-4, dtype=torch.complex64, device=device)

    voltage = expand(compact)
    background = reference.expand(batch, -1, -1, -1).contiguous()
    material = properties.expand(batch, -1).contiguous()
    group = torch.zeros(batch, dtype=torch.long, device=device)

    with torch.inference_mode():
        logits, fields = model(voltage, background, material, group)

    mask = (logits.sigmoid() >= THRESHOLD) & (assets.fov > 0)
    print(f"geometry logits {tuple(logits.shape)}, auxiliary fields {tuple(fields.shape)}")
    print(f"predicted target pixels per case: {mask[:, 0].sum((1, 2)).tolist()}")
    print(f"field of view pixels: {int(assets.fov.sum())}")


if __name__ == "__main__":
    main()
