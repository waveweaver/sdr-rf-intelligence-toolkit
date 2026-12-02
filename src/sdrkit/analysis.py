"""Measurement and estimation: PSD, channel power, OFDM synchronisation, EVM, IQ-imbalance
estimation and CFAR interference detection."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from .signals import OfdmConfig


def psd(x: np.ndarray, fs: float = 1.0, nperseg: int = 1024):
    """Welch PSD (two-sided, centred). Returns (frequencies, power per Hz)."""
    f, p = sps.welch(x, fs=fs, nperseg=min(nperseg, x.size), return_onesided=False,
                     scaling="density", detrend=False)
    return np.fft.fftshift(f), np.fft.fftshift(p)


def channel_power_db(f: np.ndarray, p: np.ndarray, f_lo: float, f_hi: float) -> float:
    m = (f >= f_lo) & (f <= f_hi)
    return float(10 * np.log10(np.trapezoid(p[m], f[m])))


def spectrogram(x: np.ndarray, fs: float = 1.0, nperseg: int = 256):
    f, t, s = sps.spectrogram(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2,
                              return_onesided=False, mode="psd", detrend=False)
    return np.fft.fftshift(f), t, np.fft.fftshift(s, axes=0)


# ------------------------------------------------------------------ OFDM synchronisation
def cp_metric(x: np.ndarray, cfg: OfdmConfig) -> np.ndarray:
    """van de Beek / Sandell / Borjesson cyclic-prefix correlation: complex correlation of each
    CP-length window with the window one FFT length later."""
    n, l = cfg.n_fft, cfg.n_cp
    prod = x[: x.size - n] * np.conj(x[n:])
    kernel = np.ones(l)
    return np.convolve(prod, kernel, mode="valid")


def ofdm_sync(x: np.ndarray, cfg: OfdmConfig, n_symbols: int | None = None):
    """Estimate symbol timing and fractional CFO from the cyclic prefix (maximum-likelihood
    estimator of van de Beek et al., 1997, accumulated over symbols).

    Returns (timing offset in samples within one symbol period, CFO in cycles per sample).
    The CFO estimate is unambiguous for |CFO| < 1 / (2 * n_fft)."""
    sym_len = cfg.n_fft + cfg.n_cp
    g = cp_metric(x, cfg)
    n_sym = n_symbols or (g.size // sym_len)
    folded = g[: n_sym * sym_len].reshape(n_sym, sym_len).sum(axis=0)
    t = int(np.argmax(np.abs(folded)))
    eps = -np.angle(folded[t]) / (2 * np.pi * cfg.n_fft)
    return t, float(eps)


def cfo_std_theory(cfg: OfdmConfig, snr_db: float, n_symbols: int) -> float:
    """Large-sample standard deviation of the CP-correlation CFO estimate (cycles per sample).

    Derivation: the estimator takes the phase of a sum of M = n_cp * n_symbols products
    r(n) r*(n + N). For unit signal power S = 1 and noise power s2 = 1 / SNR, each product has
    mean S and complex noise variance 2*S*s2 + s2^2, so for large M the phase error has variance
    (2*S*s2 + s2^2) / (2*M*S^2); the CFO is that phase divided by 2*pi*N. This is an
    approximation (it ignores the non-constant OFDM envelope), not a Cramer-Rao bound.
    """
    s2 = 10 ** (-snr_db / 10)
    m = cfg.n_cp * n_symbols
    var_phase = (2 * s2 + s2 ** 2) / (2 * m)
    return float(np.sqrt(var_phase) / (2 * np.pi * cfg.n_fft))


def ofdm_demod(x: np.ndarray, cfg: OfdmConfig, timing: int, cfo_norm: float,
               n_symbols: int) -> np.ndarray:
    """Correct CFO, strip CPs and FFT. Returns the used subcarriers, shape (symbols, n_used)."""
    n = np.arange(x.size)
    y = x * np.exp(-1j * 2 * np.pi * cfo_norm * n)
    sym_len = cfg.n_fft + cfg.n_cp
    start = (timing + cfg.n_cp) % sym_len
    if start < cfg.n_cp:
        start += sym_len
    blocks = []
    for k in range(n_symbols):
        s = start + k * sym_len
        if s + cfg.n_fft > y.size:
            break
        blocks.append(np.fft.fft(y[s:s + cfg.n_fft]) / np.sqrt(cfg.n_fft))
    return np.array(blocks)[:, cfg.used_bins]


def evm_percent(rx: np.ndarray, ref: np.ndarray, equalise: bool = True) -> float:
    """RMS EVM in percent. With equalise=True a single complex gain (least squares) is removed
    first, as a receiver's channel estimate would."""
    rx, ref = rx.ravel(), ref.ravel()
    if equalise:
        rx = rx * (np.vdot(rx, ref) / np.vdot(rx, rx))
    return float(100 * np.sqrt(np.mean(np.abs(rx - ref) ** 2) / np.mean(np.abs(ref) ** 2)))


def iq_imbalance_estimate(x: np.ndarray) -> tuple[float, float]:
    """Blind gain (dB) and phase (degrees) imbalance from second-order statistics, assuming a
    proper (circular) transmitted signal: E[I^2] = E[Q^2] and E[IQ] = 0 before the receiver."""
    i, q = x.real - x.real.mean(), x.imag - x.imag.mean()
    pi_, pq = np.mean(i * i), np.mean(q * q)
    g = np.sqrt(pq / pi_)
    sin_phi = -np.mean(i * q) / np.sqrt(pi_ * pq)
    return float(20 * np.log10(g)), float(np.rad2deg(np.arcsin(np.clip(sin_phi, -1, 1))))


# ------------------------------------------------------------------ interference detection
def ca_cfar(power: np.ndarray, guard: int = 2, train: int = 16, pfa: float = 1e-3) -> np.ndarray:
    """Cell-averaging CFAR along the last axis of a power array (e.g. spectrogram columns or a
    PSD). The threshold multiplier assumes exponentially distributed noise power."""
    n_train = 2 * train
    alpha = n_train * (pfa ** (-1 / n_train) - 1)
    k = np.r_[np.ones(train), np.zeros(2 * guard + 1), np.ones(train)] / n_train
    pad = train + guard
    padded = np.concatenate([power[..., -pad:], power, power[..., :pad]], axis=-1)
    noise = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), -1, padded)
    return power > alpha * noise


def detect_interference_averaged(x: np.ndarray, fs: float = 1.0, nperseg: int = 256,
                                 pfa: float = 1e-3, train: int = 16, guard: int = 2):
    """Greatest-of CFAR on the frame-averaged spectrum. Averaging K periodogram frames turns the
    exponential noise power of one frame into a scaled chi-square with 2K degrees of freedom,
    so the threshold over the local noise mean is chi2.ppf(1 - pfa, 2K) / 2K, far lower than
    the single-frame factor, which buys sensitivity for persistent interferers.
    Frames overlap by 50%, so they are not fully independent and the false-alarm rate can be
    above the nominal pfa (measured in the validation experiment)."""
    from scipy.stats import chi2

    f, _, s = spectrogram(x, fs, nperseg)
    k = s.shape[1]
    avg = s.mean(axis=1)
    pad = train + guard
    padded = np.r_[avg[-pad:], avg, avg[:pad]]
    win = np.ones(train) / train
    lead = np.convolve(padded, win, mode="valid")[: avg.size]           # cells before the guard
    lag = np.convolve(padded, win, mode="valid")[2 * guard + 1 + train:][: avg.size]
    # Greatest-of: the larger of the two noise estimates, so a cell just inside the occupied
    # band is not compared with the empty guard band next to it.
    noise = np.maximum(lead, lag)
    factor = chi2.ppf(1 - pfa, 2 * k) / (2 * k)
    return f, avg / noise, avg > factor * noise


def detect_interference(x: np.ndarray, fs: float = 1.0, nperseg: int = 256, pfa: float = 1e-3,
                        persistence: float = 0.5):
    """Frequency bins flagged by CFAR in at least `persistence` of the spectrogram frames.
    Returns (frequencies, fraction of frames flagged, boolean detections)."""
    f, _, s = spectrogram(x, fs, nperseg)
    hits = ca_cfar(s.T, pfa=pfa)  # per frame, along frequency
    frac = hits.mean(axis=0)
    return f, frac, frac >= persistence
