# Y-Net

Y-Net reconstructs the position and contour of an object inside a circular
electrical impedance tomography (EIT) sensor. It takes complex boundary
voltages measured at two frequencies with the object present, together with a
matched background measurement, and returns a binary mask of the object on a
`64 x 64` grid.

This repository contains the training and scoring code, the pretrained
weights, and the sensitivity operator they were trained with.

![Y-Net architecture](docs/figures/architecture.png)

*The two input branches feed a shared encoder-decoder. The upper branch
projects normalized voltage differences onto the imaging grid with a fixed
sensitivity operator at three regularization strengths. The lower branch keeps
the measurements before projection. The mask is the first output channel.*

## Installation

Python 3.11 or later with a CUDA-capable PyTorch build.

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` pins the two libraries the code imports: NumPy and PyTorch.
A CUDA device is assumed throughout; the training entry points call
`torch.cuda` unconditionally.

### Experimental environment

| Component | Configuration |
| --- | --- |
| Operating system | Windows 11 Pro, 64-bit (build 26200) |
| CPU | Intel Core i7-14700HX, 20 cores / 28 threads |
| Memory | 32 GB |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12 GB |
| Driver | 621.40 |
| Python | 3.14.5 |
| PyTorch | 2.14.0+cu130 (CUDA 13.0, cuDNN 9.24) |
| NumPy | 2.5.3 |

## Running the released weights

```bash
python examples/inspect_pretrained.py
```

This loads `assets/BG_455.npz` and `weights/full_pretrained.pt`, builds the
network, and runs one forward pass on synthetic input so you can confirm the
environment works. It prints the output shapes and the number of predicted
target pixels. The input is random, so an empty mask is the expected result.

To use the model in your own code, pass the compact measurement tables through
`expand()` and broadcast the background:

```python
import numpy as np
import torch
from fit import Assets, expand

device = torch.device("cuda:0")
assets = Assets("assets", device)
state = torch.load("weights/full_pretrained.pt", map_location="cpu", weights_only=True)
model = assets.make_model("full", state["norm"])
model.load_state_dict(state["model"], strict=True)
model.eval()

compact = torch.as_tensor(voltage_16x32, dtype=torch.complex64, device=device)   # (N, 2, 16, 32)
batch = len(compact)
voltage = expand(compact)                                                        # (N, 2, 32, 32)
background = assets.refs[0].expand(batch, -1, -1, -1).contiguous()
material = assets.properties[0].expand(batch, -1).contiguous()
group = torch.zeros(batch, dtype=torch.long, device=device)

with torch.inference_mode():
    logits, fields = model(voltage, background, material, group)
mask = (logits.sigmoid() >= 0.5) & (assets.fov > 0)
```

The model expects four arguments.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `voltage` | `(N, 2, 32, 32)` complex | terminal potentials of the target measurement |
| `background` | `(N, 2, 32, 32)` complex | terminal potentials of the matched background |
| `material` | `(N, 4)` float | background conductivity and permittivity at 30 and 50 kHz |
| `group` | `(N,)` long | background index; `0` for the released single operator |

Rows `0-15` of the `32 x 32` table are the independent drives and rows `16-31`
repeat them with reversed polarity. The second axis holds 30 kHz and 50 kHz.
On disk the compact form `(N, 2, 16, 32)` is used and `expand()` restores the
full table. Both the target and the background are grounded at the return
terminal before any difference is taken (see
[Measurement protocol](#measurement-protocol)).

## Training

### Pretraining

Pretraining uses simulated cases. `fit.Assets` reads a directory holding one
`BG_<sigma>.npz` per background conductivity, a `development.json` digest
manifest, a `noise.npz` noise bank, and a `development.npz` archive with
`case`, `split`, `orbit`, `sigma`, `rotations`, `voltage`, `mask` and `target`
arrays.

```bash
python fit.py train <inputs> runs/ynet --arm full --epochs 300 --seed 20261117
python fit.py score <inputs> runs/ynet
```

`--arm` selects `full`, the released configuration, or one of the ablation
configurations listed in `fit.ARMS`. Training writes `best.pt`, `last.pt`,
`history.json` and a sealed `complete.json` receipt. A resumed run stops if the
receipt, an input digest or the checkpoint hash no longer match, so an
interrupted run cannot silently change its configuration.

### Fine-tuning on measured placements

`fourfold_train.py` fine-tunes a pretrained checkpoint on the phantom folds.
The experiment root holds:

```
inputs/manifest.json    seed, SHA-256 digests of every input, checkpoint digests
inputs/BG_455.npz       sensitivity operator at 0.0455 S/m
inputs/noise.npz        noise bank
inputs/fold_01.npz      ... fold_04.npz
```

Each fold archive holds `train_case`, `train_placement`, `train_voltage`,
`train_truth` and matching `val_*` arrays. Voltages use `(N, 2, 16, 32)` and
masks use `(N, 64, 64)`. A nonzero placement identifier marks a measured
sample and zero marks a simulated replay, so every epoch mixes measured
placements with simulated ones. Calibration is specific to each fold and
enters as part of the input.

```bash
python fourfold_train.py work <root> weights <lock> full:1 full:2 full:3 full:4
```

Fine-tuning runs 100 epochs per fold. An epoch draws 24 measured placements
and 8 simulated replays at 0.0455 S/m, with a batch size of 8 and 400
optimization steps per fold. The checkpoint is selected on the measured
validation split. Fold workers take an operating-system file lock through
`msvcrt` and therefore run on Windows; the training functions themselves are
platform independent.

## Repository layout

```
fit.py                          pretraining, scoring, asset and checkpoint loading
fourfold_train.py               phantom fine-tuning on the frozen folds
worker.py                       single-GPU queue worker
ynet/study.py                   protocol constants, hashing, I/O helpers
ynet/model.py                   network, projection and loss
assets/BG_455.npz               sensitivity operator, background voltage, FOV mask
assets/noise.npz                correlated noise model from repeated empty-tank frames
assets/development.json         SHA-256 digests of the two assets above
weights/full_pretrained.pt      released checkpoint
examples/inspect_pretrained.py  forward pass with the released weights
docs/figures/                   architecture and experiment figures
```

## Implementation notes

### Measurement protocol

The sensor is a 190 mm tank with 32 electrodes. Current is injected between
opposite electrodes: electrode `i` drives against electrode `i + 16`, which
gives 16 independent drive patterns for a 32-electrode ring. Voltages are
sensed between adjacent electrodes.

Each drive pattern produces one row of terminal potentials across the 32
sensing electrodes, so one frequency fills a `32 x 32` table indexed by
(drive, sense). Only the 16 rows with `i < 16` carry a distinct excitation;
rows `16-31` are the same excitations with the current direction reversed, and
the forward model gives them the polarity-flipped potentials. Both sets are
kept because the model buffers the full table and `expand()` reconstructs the
lower half from the upper one by negation. Each frequency therefore contributes
512 independent complex entries.

Protocol constants and the three projection regularization strengths (`0.1`,
`0.01`, `0.001`) are in `ynet/study.py`.

![Measurement setup](docs/figures/phantom_setup.png)

*The 32-electrode tank, the acquisition system and one phantom placement. The
reference contour is extracted from the photograph and provides the training
label.*

### Rotational augmentation

The circular electrode arrangement is symmetric under 90 degree rotations, so
the model is trained on all four orientations. At inference the same weights
process the four reindexings of the measurement, and the four predictions are
rotated back and averaged.

![C4 training and inference](docs/figures/c4_training.png)

*Synchronized rotation of measurement and label during training, and inverse
rotation with logit averaging at inference.*

### Network

The projection operator is assembled once in complex double precision as
`P = J^H (JJ^H + lambda I)^-1`, where `J` is the homogeneous-background
sensitivity matrix at that frequency and `lambda` is scaled by the mean
diagonal of `JJ^H`. The three strengths are stacked along a channel axis, and
the real and imaginary parts of the result are concatenated, giving the 12
input channels of the projection branch.

The voltage-context branch standardizes the real and imaginary parts of the
target difference, the background difference and the normalized complex
change, and maps the flattened measurement to a `16 x 16` bottleneck through
two fully connected layers. The two branches are concatenated along channels
at the bottleneck and fused by convolution.

The decoder upsamples twice with bilinear interpolation and takes skip
connections from the two encoder scales. Its output has five channels: one
geometry logit and four auxiliary electrical-property channels supervised with
a small-weight smooth L1 term.

## License

Released under the MIT License. See `LICENSE`.
