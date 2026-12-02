"""Classical modulation classification from the fourth-order cumulant C42 (Swami & Sadler,
2000).

After matched filtering and symbol-rate sampling, the normalised cumulant
C42 / C21^2 = (E|y|^4 - |E y^2|^2 - 2 (E|y|^2)^2) / (E|y|^2)^2
takes known values:
    BPSK -2.00   QPSK -1.00   16QAM -0.68   64QAM -0.619   Gaussian-like (OFDM) 0.00

Two pitfalls found while validating this module (see the README):
* A carrier frequency offset averages E[y^2] to zero for BPSK, turning -2 into -1 (QPSK).
  BPSK leaves a spectral line in y^2 at twice the offset, so the classifier looks for that
  line, estimates the offset from it and de-rotates before computing cumulants.
* Correcting the noise bias with the M2M4 SNR estimate, which assumes a constant-modulus
  signal, badly overestimates the noise for QAM and pushed 16QAM onto QPSK. After matched
  filtering the symbol SNR is high enough that no correction is applied.
"""

from __future__ import annotations

import numpy as np

from .signals import rrc_taps

C42_THEORY = {"BPSK": -2.0, "QPSK": -1.0, "16QAM": -0.68, "64QAM": -0.619, "OFDM": 0.0}
LINE_RATIO = 50.0  # spectral-line peak / median power that counts as a line


def cumulants(y: np.ndarray) -> dict[str, float]:
    y = y - y.mean()
    c21 = np.mean(np.abs(y) ** 2)
    c20 = np.mean(y ** 2)
    c42 = np.mean(np.abs(y) ** 4) - np.abs(c20) ** 2 - 2 * c21 ** 2
    return {"c21": float(c21), "c42": float(c42.real), "c42n": float(c42.real / c21 ** 2)}


def symbol_samples(x: np.ndarray, sps: int, beta: float = 0.35) -> np.ndarray:
    """Matched filter, then pick the sampling phase with the highest mean power."""
    y = np.convolve(x, rrc_taps(beta, sps, 6), mode="same")
    phase = int(np.argmax([np.mean(np.abs(y[p::sps]) ** 2) for p in range(sps)]))
    return y[phase::sps]


def remove_bpsk_offset(y: np.ndarray) -> tuple[np.ndarray, bool]:
    """If y^2 has a spectral line (a real-valued constellation with a frequency offset),
    estimate the offset from the line and de-rotate. Returns (signal, line_found)."""
    n = 1 << int(np.ceil(np.log2(4 * y.size)))
    p = np.abs(np.fft.fft(y ** 2, n)) ** 2
    k = int(np.argmax(p))
    if p[k] < LINE_RATIO * np.median(p):
        return y, False
    f2 = np.fft.fftfreq(n)[k]  # 2 x offset, cycles per symbol
    return y * np.exp(-1j * np.pi * f2 * np.arange(y.size)), True


def classify(x: np.ndarray, sps: int = 8) -> tuple[str, float]:
    """Return (predicted class, measured normalised C42). Every input goes through the same
    processing; the classifier is not told whether a signal is single- or multi-carrier."""
    y, _ = remove_bpsk_offset(symbol_samples(x, sps))
    c = cumulants(y)["c42n"]
    return min(C42_THEORY, key=lambda k: abs(C42_THEORY[k] - c)), c
