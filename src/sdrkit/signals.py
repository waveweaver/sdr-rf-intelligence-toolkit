"""Test-signal generation with known ground truth: linear modulations and CP-OFDM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CONSTELLATIONS = {
    "BPSK": np.array([1, -1], dtype=complex),
    "QPSK": np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2),
    "16QAM": np.array([complex(i, q) for i in (-3, -1, 1, 3) for q in (-3, -1, 1, 3)])
    / np.sqrt(10),
    "64QAM": np.array([complex(i, q) for i in range(-7, 8, 2) for q in range(-7, 8, 2)])
    / np.sqrt(42),
}


def rrc_taps(beta: float, sps: int, span: int) -> np.ndarray:
    """Root-raised-cosine filter taps, unit energy."""
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            h[i] = 1 - beta + 4 * beta / np.pi
        elif beta > 0 and np.isclose(abs(ti), 1 / (4 * beta)):
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                       + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            num = np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))
            h[i] = num / (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def linear_mod(mod: str, n_symbols: int, sps: int = 8, beta: float = 0.35,
               rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pulse-shaped single-carrier signal (unit average power) and its symbols."""
    rng = rng or np.random.default_rng(0)
    sym = rng.choice(CONSTELLATIONS[mod], n_symbols)
    up = np.zeros(n_symbols * sps, dtype=complex)
    up[::sps] = sym
    x = np.convolve(up, rrc_taps(beta, sps, 6), mode="same")
    return x / np.sqrt(np.mean(np.abs(x) ** 2)), sym


@dataclass(frozen=True)
class OfdmConfig:
    n_fft: int = 256
    n_cp: int = 32
    n_used: int = 180         # active subcarriers around DC (DC itself left empty)
    mod: str = "16QAM"

    @property
    def used_bins(self) -> np.ndarray:
        half = self.n_used // 2
        return np.r_[np.arange(1, half + 1), np.arange(self.n_fft - half, self.n_fft)]


def ofdm(cfg: OfdmConfig, n_symbols: int, rng: np.random.Generator | None = None):
    """CP-OFDM time signal (unit average power) and the subcarrier symbols as transmitted
    (constellation points times the normalisation gain, about sqrt(n_fft / n_used))."""
    rng = rng or np.random.default_rng(0)
    data = rng.choice(CONSTELLATIONS[cfg.mod], (n_symbols, cfg.n_used))
    grid = np.zeros((n_symbols, cfg.n_fft), dtype=complex)
    grid[:, cfg.used_bins] = data
    td = np.fft.ifft(grid, axis=1) * np.sqrt(cfg.n_fft)
    with_cp = np.hstack([td[:, -cfg.n_cp:], td])
    x = with_cp.ravel()
    g = 1.0 / np.sqrt(np.mean(np.abs(x) ** 2))
    # Return the subcarrier symbols as transmitted, i.e. including the power normalisation
    # gain, so they are the right reference for EVM.
    return x * g, data * g
