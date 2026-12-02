"""RF impairments with explicit, documented models. Frequencies are normalised to the sample
rate (cycles per sample) unless a sample rate is passed."""

from __future__ import annotations

import numpy as np


def awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Complex white Gaussian noise for a given SNR relative to the signal's mean power."""
    p = np.mean(np.abs(x) ** 2)
    n0 = p / 10 ** (snr_db / 10)
    return x + np.sqrt(n0 / 2) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))


def cfo(x: np.ndarray, f_norm: float, phase: float = 0.0) -> np.ndarray:
    n = np.arange(x.size)
    return x * np.exp(1j * (2 * np.pi * f_norm * n + phase))


def phase_noise(x: np.ndarray, linewidth_norm: float, rng: np.random.Generator) -> np.ndarray:
    """Wiener (random-walk) phase noise; increment variance 2*pi*linewidth per sample."""
    steps = rng.standard_normal(x.size) * np.sqrt(2 * np.pi * linewidth_norm)
    return x * np.exp(1j * np.cumsum(steps))


def iq_imbalance(x: np.ndarray, gain_db: float, phase_deg: float) -> np.ndarray:
    """Receiver IQ imbalance: Q branch scaled by the gain error and rotated by the phase error."""
    g = 10 ** (gain_db / 20)
    phi = np.deg2rad(phase_deg)
    i, q = x.real, x.imag
    return i + 1j * g * (q * np.cos(phi) - i * np.sin(phi))


def dc_offset(x: np.ndarray, offset: complex) -> np.ndarray:
    return x + offset


def multipath(x: np.ndarray, delays: list[int], gains_db: list[float],
              rng: np.random.Generator) -> np.ndarray:
    """Static tapped-delay-line channel with Rayleigh tap amplitudes, normalised to unit power."""
    h = np.zeros(max(delays) + 1, dtype=complex)
    for d, g in zip(delays, gains_db, strict=True):
        h[d] += 10 ** (g / 20) * (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)
    h /= np.sqrt(np.sum(np.abs(h) ** 2))
    return np.convolve(x, h)[: x.size]


def narrowband_interferer(x: np.ndarray, f_norm: float, power_db: float,
                          rng: np.random.Generator) -> np.ndarray:
    """A tone at f_norm with power relative to the signal, random phase."""
    p = np.mean(np.abs(x) ** 2) * 10 ** (power_db / 10)
    n = np.arange(x.size)
    return x + np.sqrt(p) * np.exp(1j * (2 * np.pi * f_norm * n + rng.uniform(0, 2 * np.pi)))
