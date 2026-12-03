"""Shared constants and small helpers for the dual-frequency EIT protocol.

The measurement protocol uses 32 electrodes around a 190 mm tank. Current is
injected between opposite electrodes and the resulting complex terminal
potentials are stored as a 32 x 32 table indexed by (drive, sense). Rows 0-15
are the independent drives; rows 16-31 repeat them with reversed polarity.
Adjacent differences are taken along the sense axis of the return-grounded
potentials.
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np

HERE = Path(__file__).resolve().parent

FREQUENCIES = np.array([30000, 50000])
CURRENT = np.array([0.0005, 0.0005])  # peak amperes, code 1200 is about 1 mA peak-to-peak
GAIN = 1 + 505.865 / 800  # nominal programmable-gain transfer at VG=800

# Background and target material parameters: conductivity (S/m) and relative
# permittivity for the two frequencies, plus the contact impedance pair.
BACKGROUND = [[0.0445, 0.0445], [77.0, 77.0]]
TARGET = [[0.0, 0.0], [3.0, 3.0]]
CONTACT = [1.6e-4, 1.2e-4]

RADIUS = 0.095      # tank inner radius, metres
DEPTH = 0.0185      # water depth, metres
RIDGES = (0.1, 0.01, 0.001)  # projection regularization strengths
SEEDS = (20261114,)
EPOCHS = 300
THRESHOLD = 0.5

DIRECTED = np.eye(32, dtype=np.int8) - np.roll(np.eye(32, dtype=np.int8), 1, axis=1)
DRIVES = (np.eye(32, dtype=np.int8) - np.roll(np.eye(32, dtype=np.int8), 16, axis=1))[:16]
VALID = np.ones((32, 32), dtype=bool)
INDEPENDENT = np.arange(32)[:, None] < 16
INDEPENDENT = INDEPENDENT & VALID
assert INDEPENDENT.sum() == 512


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return Path(path).read_text(encoding="utf-8")


def read_json(path):
    return json.loads(read(path))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_name(f"{path.name}.{os.getpid()}.pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_name(f"{path.name}.{os.getpid()}.pending")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(path)


def difference(potential):
    return potential - np.roll(potential, -1, axis=-1)
