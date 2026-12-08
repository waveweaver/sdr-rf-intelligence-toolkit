"""Validation experiments on synthetic signals with known ground truth.

Each experiment runs many random trials with fixed seeds and compares the estimate with the
value that was injected, alongside an analytical reference where one exists. Results are
written to reports/results/*.csv and reports/figures/*.png by `sdrkit validate`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import analysis as A  # noqa: E402
from . import impairments as I  # noqa: E402
from .classify import C42_THEORY, classify  # noqa: E402
from .signals import OfdmConfig, linear_mod, ofdm  # noqa: E402

CFG = OfdmConfig()
SNRS = [-5, 0, 5, 10, 15, 20, 25]


def cfo_and_timing(trials: int = 200, n_symbols: int = 10, seed: int = 0) -> pd.DataFrame:
    """CP-based CFO and timing estimation vs SNR. Each trial: random data, random CFO within the
    unambiguous range, random timing offset (a random number of leading samples)."""
    rng = np.random.default_rng(seed)
    sym_len = CFG.n_fft + CFG.n_cp
    rows = []
    for snr in SNRS:
        err, hit = [], []
        for _ in range(trials):
            x, _ = ofdm(CFG, n_symbols + 1, rng)
            f = rng.uniform(-0.4, 0.4) / CFG.n_fft
            delay = int(rng.integers(0, sym_len))
            y = np.concatenate([np.zeros(delay, complex), x])[: (n_symbols + 1) * sym_len]
            y = I.awgn(I.cfo(y, f), snr, rng)
            t_hat, f_hat = A.ofdm_sync(y, CFG, n_symbols)
            err.append(f_hat - f)
            hit.append(abs(((t_hat - delay + sym_len // 2) % sym_len) - sym_len // 2) <= 2)
        rows.append({"snr_db": snr, "cfo_rmse": float(np.sqrt(np.mean(np.square(err)))),
                     "cfo_std_theory": A.cfo_std_theory(CFG, snr, n_symbols),
                     "timing_within_2_samples": float(np.mean(hit)), "trials": trials})
    return pd.DataFrame(rows)


def evm_vs_snr(n_symbols: int = 20, seed: int = 1) -> pd.DataFrame:
    """EVM after ideal synchronisation, without equalisation.

    AWGN: the signal is normalised over all samples but only n_used of n_fft subcarriers carry
    power, so the per-subcarrier SNR is SNR x n_fft / n_used and the expected EVM is
    100 / sqrt(SNR x n_fft / n_used) percent.
    Phase noise (Wiener, linewidth 1e-6 of the sample rate) with the per-symbol common phase
    error removed, as a receiver does with pilots: what remains is inter-carrier interference,
    which sets an EVM floor at high SNR."""
    rng = np.random.default_rng(seed)
    rows = []
    for snr in SNRS:
        x, data = ofdm(CFG, n_symbols, rng)
        y = I.awgn(x, snr, rng)
        sym = A.ofdm_demod(y, CFG, 0, 0.0, n_symbols)
        z = A.ofdm_demod(I.phase_noise(y, 1e-6, rng), CFG, 0, 0.0, n_symbols)
        cpe = np.angle(np.sum(z * np.conj(data), axis=1, keepdims=True))
        rows.append({"snr_db": snr, "evm_awgn_pct": A.evm_percent(sym, data, equalise=False),
                     "evm_theory_pct": 100 / np.sqrt(10 ** (snr / 10) * CFG.n_fft / CFG.n_used),
                     "evm_phase_noise_cpe_corrected_pct":
                         A.evm_percent(z * np.exp(-1j * cpe), data, equalise=False)})
    return pd.DataFrame(rows)


def iq_imbalance(trials: int = 100, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(trials):
        g, p = rng.uniform(-1.5, 1.5), rng.uniform(-5, 5)
        x, _ = linear_mod("QPSK", 4000, rng=rng)
        y = I.awgn(I.iq_imbalance(x, g, p), 25, rng)
        g_hat, p_hat = A.iq_imbalance_estimate(y)
        rows.append({"gain_db": g, "gain_db_hat": g_hat, "phase_deg": p, "phase_deg_hat": p_hat})
    return pd.DataFrame(rows)


def cfar(trials: int = 100, seed: int = 3) -> pd.DataFrame:
    """Detecting a tone inside an OFDM band (20 dB SNR, 40 symbols): probability of detection
    vs tone power relative to the whole OFDM signal, and false alarms on the same captures
    without the tone, at a nominal Pfa of 1e-3 per bin. Two detectors: single-frame CA-CFAR
    with 50% frame persistence, and CFAR on the frame-averaged spectrum."""
    rng = np.random.default_rng(seed)
    rows = []
    f_tone = 40 / CFG.n_fft  # inside the occupied band
    detectors = (("single-frame", A.detect_interference),
                 ("averaged", A.detect_interference_averaged))
    for p_db in [-35, -30, -25, -20, -15, -10, -5]:
        det = {name: 0 for name, _ in detectors}
        fa = {name: 0 for name, _ in detectors}
        for _ in range(trials):
            x = I.awgn(ofdm(CFG, 40, rng)[0], 20, rng)
            y = I.narrowband_interferer(x, f_tone, p_db, rng)
            for name, fn in detectors:
                f, _, hits = fn(y)
                det[name] += bool(hits[np.argmin(np.abs(f - f_tone))])
                fa[name] += int(fn(x)[2].sum())
        for name, _ in detectors:
            rows.append({"detector": name, "interferer_db_rel_signal": p_db,
                         "detection_prob": det[name] / trials,
                         "false_alarm_rate_per_bin": fa[name] / (trials * 256),
                         "trials": trials})
    return pd.DataFrame(rows)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial confidence interval for k successes in n trials."""
    from scipy.stats import beta

    a = (1 - level) / 2
    lo = beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def false_alarm(pfas=(1e-3, 1e-4), expected: int = 100, seed: int = 5) -> pd.DataFrame:
    """Measured false-alarm rate of both detectors on noise-only captures, at each design Pfa.

    The captures are complex white Gaussian noise of the same length as the 40-symbol OFDM
    captures in `cfar`, so the spectrogram has the same frame count K. Each detector is run until
    at least `expected` / Pfa cells have been tested, which gives about `expected` false alarms
    if the design value holds and a 95% interval of roughly +/-20%. A design Pfa outside the
    measured Clopper-Pearson interval means the threshold is miscalibrated.

    single-frame: CA-CFAR on each spectrogram frame (the per-frame decision, before the
    persistence rule). averaged: greatest-of CFAR on the frame-averaged spectrum."""
    rng = np.random.default_rng(seed)
    n = ofdm(CFG, 40, rng)[0].size
    rows = []
    for pfa in pfas:
        need = int(np.ceil(expected / pfa))
        for name in ("single-frame", "averaged"):
            hits = cells = 0
            while cells < need:
                x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
                if name == "single-frame":
                    _, _, s = A.spectrogram(x)
                    h = A.ca_cfar(s.T, pfa=pfa)
                    frames = s.shape[1]
                else:
                    h = A.detect_interference_averaged(x, pfa=pfa)[2]
                    frames = A.spectrogram(x)[2].shape[1]
                hits += int(h.sum())
                cells += h.size
            lo, hi = clopper_pearson(hits, cells)
            rows.append({"detector": name, "design_pfa": pfa, "frames_K": frames,
                         "cells": cells, "false_alarms": hits,
                         "measured_pfa": hits / cells, "ci95_lo": lo, "ci95_hi": hi,
                         "design_inside_ci": bool(lo <= pfa <= hi)})
    return pd.DataFrame(rows)


def modulation(trials: int = 100, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for snr in [0, 5, 10, 15, 20]:
        for mod in ("BPSK", "QPSK", "16QAM", "64QAM", "OFDM"):
            ok = 0
            for _ in range(trials):
                x = ofdm(CFG, 32, rng)[0] if mod == "OFDM" else linear_mod(mod, 1024, rng=rng)[0]
                y = I.awgn(I.cfo(x, rng.uniform(-1e-3, 1e-3)), snr, rng)
                ok += classify(y)[0] == mod  # identical processing for every signal
            rows.append({"snr_db": snr, "modulation": mod, "accuracy": ok / trials,
                         "trials": trials})
    return pd.DataFrame(rows)


def run(reports: Path) -> dict[str, pd.DataFrame]:
    res, figs = reports / "results", reports / "figures"
    res.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    out = {"cfo_timing": cfo_and_timing(), "evm": evm_vs_snr(), "iq_imbalance": iq_imbalance(),
           "cfar": cfar(), "false_alarm": false_alarm(), "modulation": modulation()}
    for k, v in out.items():
        v.to_csv(res / f"{k}.csv", index=False)

    c = out["cfo_timing"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].semilogy(c.snr_db, c.cfo_rmse * CFG.n_fft, "o-", label="measured RMSE")
    ax[0].semilogy(c.snr_db, c.cfo_std_theory * CFG.n_fft, "--", label="large-sample theory")
    ax[0].set_xlabel("SNR (dB)")
    ax[0].set_ylabel("CFO error (fraction of subcarrier spacing)")
    ax[0].legend()
    ax[1].plot(c.snr_db, c.timing_within_2_samples, "o-")
    ax[1].set_xlabel("SNR (dB)")
    ax[1].set_ylabel("timing found within +/-2 samples")
    fig.suptitle(f"CP-based OFDM sync, N={CFG.n_fft}, CP={CFG.n_cp}, 10 symbols, "
                 f"{c.trials.iloc[0]} trials per point")
    fig.tight_layout()
    fig.savefig(figs / "cfo_timing.png", dpi=150)
    plt.close(fig)

    e = out["evm"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.semilogy(e.snr_db, e.evm_awgn_pct, "o-", label="measured, AWGN")
    ax.semilogy(e.snr_db, e.evm_theory_pct, "--", label="theory (per-subcarrier SNR)")
    ax.semilogy(e.snr_db, e.evm_phase_noise_cpe_corrected_pct, "s-",
                label="+ phase noise, CPE removed")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("EVM (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "evm.png", dpi=150)
    plt.close(fig)

    m = out["modulation"].pivot(index="snr_db", columns="modulation", values="accuracy")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for col in C42_THEORY:
        ax.plot(m.index, m[col], "o-", label=col)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("accuracy")
    ax.set_title("Cumulant (C42) modulation classifier")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "modulation.png", dpi=150)
    plt.close(fig)
    return out
