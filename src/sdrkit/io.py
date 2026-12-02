"""IQ recording I/O: SigMF (the format DeepSig and GNU Radio tooling use) and raw cf32 files.

Only the SigMF core namespace fields the toolkit needs are read and written; recordings
written here validate against the SigMF core schema for those fields.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

DTYPES = {"cf32_le": np.dtype("<c8"), "ci16_le": np.dtype("<i2")}


def write_sigmf(base: Path, x: np.ndarray, sample_rate: float, center_freq: float,
                description: str = "", annotations: list[dict] | None = None) -> None:
    base = Path(base)
    x.astype(np.complex64).tofile(base.with_suffix(".sigmf-data"))
    meta = {
        "global": {"core:datatype": "cf32_le", "core:sample_rate": sample_rate,
                   "core:version": "1.0.0", "core:description": description,
                   "core:recorder": "sdrkit"},
        "captures": [{"core:sample_start": 0, "core:frequency": center_freq,
                      "core:datetime": dt.datetime.now(dt.timezone.utc)
                      .strftime("%Y-%m-%dT%H:%M:%S.%fZ")}],
        "annotations": annotations or [],
    }
    base.with_suffix(".sigmf-meta").write_text(json.dumps(meta, indent=2))


def read_sigmf(base: Path) -> tuple[np.ndarray, dict]:
    base = Path(base)
    meta = json.loads(base.with_suffix(".sigmf-meta").read_text())
    dtype = meta["global"]["core:datatype"]
    raw = base.with_suffix(".sigmf-data")
    if dtype == "cf32_le":
        x = np.fromfile(raw, dtype=DTYPES[dtype]).astype(np.complex128)
    elif dtype == "ci16_le":
        v = np.fromfile(raw, dtype=DTYPES[dtype]).astype(np.float64) / 32768.0
        x = v[0::2] + 1j * v[1::2]
    else:
        raise ValueError(f"unsupported SigMF datatype {dtype}")
    return x, meta


def read_cf32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<c8").astype(np.complex128)
