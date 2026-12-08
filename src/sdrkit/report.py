"""Automated analysis report for one IQ capture (SigMF): PSD, spectrogram, occupied bandwidth,
DC offset, IQ imbalance, interference detections, and - if an OFDM numerology is given - CP
synchronisation, CFO and an EVM estimate from decision-directed demodulation. Writes
<name>_report.md and <name>_report.json (the same values) and <name>_spectrum.png."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import analysis as A  # noqa: E402
from .io import read_sigmf  # noqa: E402
from .signals import CONSTELLATIONS, OfdmConfig  # noqa: E402


def occupied_bw(f: np.ndarray, p: np.ndarray, share: float = 0.99) -> float:
    c = np.cumsum(p) / np.sum(p)
    lo, hi = f[np.searchsorted(c, (1 - share) / 2)], f[np.searchsorted(c, 1 - (1 - share) / 2)]
    return float(hi - lo)


def analyse(base: Path, out_dir: Path, ofdm_cfg: OfdmConfig | None = None) -> dict:
    x, meta = read_sigmf(base)
    fs = float(meta["global"]["core:sample_rate"])
    out_dir.mkdir(parents=True, exist_ok=True)
    f, p = A.psd(x, fs)
    g_db, phi = A.iq_imbalance_estimate(x)
    fi, ratio, hits = A.detect_interference_averaged(x, fs)
    res = {"samples": int(x.size), "sample_rate": fs,
           "center_freq": meta["captures"][0].get("core:frequency"),
           "power_dbfs": float(10 * np.log10(np.mean(np.abs(x) ** 2))),
           "occupied_bw_99_hz": occupied_bw(f, p),
           "dc_offset_db_rel": float(20 * np.log10(abs(x.mean()) / np.sqrt(np.mean(np.abs(x) ** 2))
                                                   + 1e-12)),
           "iq_gain_imbalance_db": g_db, "iq_phase_imbalance_deg": phi,
           "interference_hz": [float(v) for v in fi[hits]]}
    if ofdm_cfg:
        n_sym = x.size // (ofdm_cfg.n_fft + ofdm_cfg.n_cp) - 1
        t, eps = A.ofdm_sync(x, ofdm_cfg, n_sym)
        sym = A.ofdm_demod(x, ofdm_cfg, t, eps, n_sym)
        sym = sym * (np.sqrt(np.mean(np.abs(CONSTELLATIONS[ofdm_cfg.mod]) ** 2))
                     / np.sqrt(np.mean(np.abs(sym) ** 2)))
        pts = CONSTELLATIONS[ofdm_cfg.mod]
        dec = pts[np.argmin(np.abs(sym.ravel()[:, None] - pts[None, :]), axis=1)]
        res.update(timing_offset=int(t), cfo_hz=float(eps * fs),
                   evm_decision_directed_pct=A.evm_percent(sym.ravel(), dec, equalise=True))

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(f / 1e6, 10 * np.log10(p + 1e-20))
    for h in res["interference_hz"]:
        ax[0].axvline(h / 1e6, color="r", lw=0.8)
    ax[0].set_xlabel("MHz from centre")
    ax[0].set_ylabel("PSD (dB/Hz)")
    fs_, ts, s = A.spectrogram(x, fs)
    ax[1].pcolormesh(ts * 1e3, fs_ / 1e6, 10 * np.log10(s + 1e-20), shading="auto")
    ax[1].set_xlabel("ms")
    ax[1].set_ylabel("MHz")
    fig.suptitle(meta["global"].get("core:description", base.name))
    fig.tight_layout()
    fig.savefig(out_dir / f"{base.name}_spectrum.png", dpi=130)
    plt.close(fig)
    lines = [f"# RF analysis: {base.name}", ""] + [f"* {k}: {v}" for k, v in res.items()]
    (out_dir / f"{base.name}_report.md").write_text("\n".join(lines) + "\n")
    (out_dir / f"{base.name}_report.json").write_text(json.dumps(res, indent=2) + "\n")
    return res
