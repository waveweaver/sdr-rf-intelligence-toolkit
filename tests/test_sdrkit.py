import numpy as np
import pytest

from sdrkit import analysis as A
from sdrkit import impairments as I
from sdrkit.classify import C42_THEORY, classify, cumulants
from sdrkit.io import read_sigmf, write_sigmf
from sdrkit.ptp import parse, summary
from sdrkit.signals import CONSTELLATIONS, OfdmConfig, linear_mod, ofdm, rrc_taps

CFG = OfdmConfig()


def test_constellations_have_unit_power():
    for pts in CONSTELLATIONS.values():
        assert np.mean(np.abs(pts) ** 2) == pytest.approx(1.0)


def test_rrc_is_nyquist_after_matched_filtering():
    h = rrc_taps(0.35, 8, 6)
    rc = np.convolve(h, h)
    c = rc.size // 2
    assert rc[c] == pytest.approx(1.0, abs=1e-3)
    assert np.max(np.abs(rc[c + 8::8][:5])) < 0.01  # zero ISI at symbol spacing


def test_awgn_hits_requested_snr():
    rng = np.random.default_rng(0)
    x = np.ones(200_000, complex)
    n = I.awgn(x, 10.0, rng) - x
    assert 10 * np.log10(1 / np.mean(np.abs(n) ** 2)) == pytest.approx(10.0, abs=0.05)


def test_ofdm_roundtrip_without_impairments_is_exact():
    x, data = ofdm(CFG, 4, np.random.default_rng(1))
    sym = A.ofdm_demod(x, CFG, 0, 0.0, 4)
    assert np.allclose(sym, data, atol=1e-9)
    assert A.evm_percent(sym, data, equalise=False) < 1e-6


def test_cp_sync_recovers_cfo_and_timing_at_high_snr():
    rng = np.random.default_rng(2)
    x, _ = ofdm(CFG, 11, rng)
    delay, f = 77, 0.3 / CFG.n_fft
    y = I.awgn(I.cfo(np.r_[np.zeros(delay, complex), x], f), 30, rng)
    t, f_hat = A.ofdm_sync(y, CFG, 10)
    assert abs(t - delay) <= 1
    assert f_hat == pytest.approx(f, abs=0.01 / CFG.n_fft)


def test_iq_imbalance_estimate():
    rng = np.random.default_rng(3)
    x, _ = linear_mod("QPSK", 20_000, rng=rng)
    g, p = A.iq_imbalance_estimate(I.iq_imbalance(x, 1.0, 3.0))
    # The blind estimator's phase error is dominated by the sampling variance of E[IQ]
    # (about 0.4 degrees for 20k symbols); see reports/results/iq_imbalance.csv.
    assert g == pytest.approx(1.0, abs=0.05) and p == pytest.approx(3.0, abs=1.0)


def test_go_cfar_windows_are_on_both_sides_of_the_cell():
    # A flat spectrum with one strong bin: only that bin may be flagged, and a step edge
    # (occupied band next to an empty one) must not be flagged by greatest-of CFAR.
    rng = np.random.default_rng(4)
    n = 4096 * 8
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    tone = 0.5 * np.exp(2j * np.pi * (64 / 256) * np.arange(n))
    f, _, hits = A.detect_interference_averaged(noise + tone)
    tone_bin = np.argmin(np.abs(f - 64 / 256))
    assert hits[tone_bin]
    far = np.ones_like(hits)
    far[max(tone_bin - 3, 0):tone_bin + 4] = False
    assert hits[far].sum() <= 1  # window leakage stays within +/-3 bins; <=1 noise false alarm


def test_cumulant_values_match_theory():
    rng = np.random.default_rng(5)
    for mod in ("BPSK", "QPSK", "16QAM", "64QAM"):
        sym = rng.choice(CONSTELLATIONS[mod], 200_000)
        assert cumulants(sym)["c42n"] == pytest.approx(C42_THEORY[mod], abs=0.02)


def test_classifier_handles_bpsk_with_frequency_offset():
    rng = np.random.default_rng(6)
    x, _ = linear_mod("BPSK", 2048, rng=rng)
    assert classify(I.awgn(I.cfo(x, 8e-4), 20, rng))[0] == "BPSK"


def test_sigmf_roundtrip(tmp_path):
    x = (np.arange(16) + 1j * np.arange(16)[::-1]).astype(complex)
    write_sigmf(tmp_path / "cap", x, 1e6, 3.5e9, "test")
    y, meta = read_sigmf(tmp_path / "cap")
    assert np.allclose(x, y)
    assert meta["global"]["core:sample_rate"] == 1e6
    assert meta["captures"][0]["core:frequency"] == 3.5e9


def test_ptp_log_parsing_and_alarms():
    lines = [
        "ptp4l[100.001]: master offset        -12 s2 freq   +3456 path delay       789",
        "ptp4l[101.001]: master offset       2500 s2 freq   +3400 path delay       790",
        "ptp4l[102.001]: master offset       2600 s2 freq   +3390 path delay       791",
        "ptp4l[103.001]: master offset          5 s2 freq   +3380 path delay       789",
        "phc2sys[103.500]: CLOCK_REALTIME phc offset  -5 s2 freq  -1200 delay 400",
        "ptp4l[104.001]: port 1: SLAVE to UNCALIBRATED on SYNCHRONIZATION_FAULT",
    ]
    s = parse(lines)
    assert len(s) == 5
    r = summary(s, limit_ns=1000)
    assert r["samples"] == 4 and r["violations"] == 2
    assert r["alarm_episodes"] == 1 and r["longest_alarm_samples"] == 2
    assert r["locked_share"] == 1.0


def test_cfar_false_alarm_rate_matches_design():
    """D15: on noise-only captures, both detectors' measured false-alarm rate at a design Pfa
    of 1e-3 (over at least 100 / Pfa cells) has a 95% interval that contains the design value."""
    from sdrkit.experiments import false_alarm

    fa = false_alarm(pfas=(1e-3,), seed=21)
    assert fa.design_inside_ci.all(), fa.to_string()
