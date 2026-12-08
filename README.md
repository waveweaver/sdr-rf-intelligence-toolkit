# sdr-rf-intelligence-toolkit

A Python toolkit for analysing IQ recordings: power spectra and spectrograms, OFDM timing
and carrier-frequency-offset (CFO) estimation, EVM, IQ-imbalance and DC-offset measurement,
narrowband interference detection, modulation classification, SigMF I/O, and monitoring of
linuxptp timing logs.

**Hardware status:** nothing here has been run on an SDR or a live PTP network yet. Every
estimator is validated on synthetic signals where the injected impairment is known, and the
measured error is compared with an analytical reference where one exists. SDR capture
(USRP/UHD, SoapySDR) and over-the-air validation are the next phase; no hardware backend is
included until it can be tested.

## What it does

| Module | Contents |
|---|---|
| `signals` | RRC-shaped BPSK/QPSK/16QAM/64QAM, CP-OFDM (256-point FFT, 32-sample CP, 180 used subcarriers) with the transmitted symbols returned as the EVM reference |
| `impairments` | AWGN, CFO, Wiener phase noise, receiver IQ imbalance, DC offset, Rayleigh tapped-delay-line multipath, tone interferers |
| `analysis` | Welch PSD, spectrogram, channel power; CP-correlation timing and CFO estimation (van de Beek et al., 1997); OFDM demodulation and EVM; blind IQ-imbalance estimation; single-frame CA-CFAR and greatest-of CFAR on the frame-averaged spectrum |
| `classify` | C42 cumulant modulation classifier (Swami & Sadler, 2000) |
| `io` | SigMF (core fields) and raw cf32 |
| `ptp` | parses ptp4l / phc2sys servo lines; offset statistics, locked-state share, alarm episodes against a chosen limit |
| `report` | one-page analysis of a SigMF capture: spectrum, occupied bandwidth, DC, IQ imbalance, interferers, OFDM sync and decision-directed EVM |

## Validation results

From `sdrkit validate` (fixed seeds; tables in [reports/results/](reports/results/)).

**OFDM CFO and timing** (10 symbols, 200 trials per SNR, random CFO and timing per trial).
The measured CFO error follows the large-sample error model derived in
`analysis.cfo_std_theory` within the trial-to-trial spread at every SNR (e.g. 10 dB: RMSE
1.10e-5 vs 1.13e-5 cycles/sample, 0.3% of a subcarrier spacing). Timing is found within
+/-2 samples in 99.5% of trials at 0 dB and 82.5% at -5 dB.

![CFO and timing](reports/figures/cfo_timing.png)

**EVM** after ideal synchronisation matches the per-subcarrier-SNR prediction
100/sqrt(SNR x N/N_used) within 1% (10 dB: 26.53% measured vs 26.52%). With Wiener phase noise
(linewidth 1e-6 of the sample rate) and the per-symbol common phase error removed, the
remaining inter-carrier interference raises the high-SNR EVM slightly (25 dB: 4.85% vs 4.67%).

**IQ imbalance** (QPSK, 25 dB SNR, 100 random gain/phase errors up to 1.5 dB / 5 degrees):
mean absolute error 0.007 dB in gain and 0.75 degrees in phase. The phase error is the
sampling variance of the blind estimator, which assumes the transmitted signal is circular.

**Interference detection** (tone inside a 20 dB SNR OFDM band, 100 trials per level, nominal
false-alarm probability 1e-3 per bin):

| Tone power vs OFDM signal | -30 dB | -25 dB | -20 dB | -15 dB | -10 dB |
|---|---|---|---|---|---|
| Single-frame CA-CFAR, 50% persistence | 0% | 0% | 0% | 0% | 100% |
| Greatest-of CFAR on averaged spectrum | 4% | 66% | 100% | 100% | 100% |

Averaging the spectrum before CFAR detects tones 10-15 dB weaker. Measured false-alarm rate
of the averaged detector on these captures: 0-0.012% per bin.

**False-alarm calibration** (noise-only captures, at least 100 / Pfa cells per row, 95%
Clopper-Pearson intervals, [false_alarm.csv](reports/results/false_alarm.csv)):

| Detector | Design Pfa | Measured Pfa | 95% interval | Cells |
|---|---|---|---|---|
| Single-frame CA-CFAR (per frame, before persistence) | 1e-3 | 1.09e-3 | 0.91-1.30e-3 | 113,920 |
| Single-frame CA-CFAR | 1e-4 | 1.06e-4 | 0.87-1.28e-4 | 1,002,496 |
| Greatest-of CFAR, averaged spectrum | 1e-3 | 0.86e-3 | 0.69-1.06e-3 | 100,096 |
| Greatest-of CFAR, averaged spectrum | 1e-4 | 0.90e-4 | 0.72-1.11e-4 | 1,000,192 |

The averaged detector used to set its threshold with the chi-square factor
`chi2.ppf(1 - Pfa, 2K) / 2K`, which assumes K independent frames and an exactly known noise
level. With 50%-overlapping frames and a 16-cell noise estimate, that threshold was too low:
the measured false-alarm rate was 3.4x the design value at Pfa 1e-3 and 7x at 1e-4. The
threshold multiplier is now calibrated on simulated white noise for the capture length in use
(`averaged_cfar_factor` in `src/sdrkit/analysis.py`), and every design value lies inside its
measured interval. The detection rates above are with the calibrated threshold.

**Modulation classification** (C42 cumulant, 100 trials per cell, random CFO up to 1e-3
cycles/sample, identical processing for every signal):

| SNR | BPSK | QPSK | 16QAM | 64QAM | OFDM |
|---|---|---|---|---|---|
| 0 dB | 100% | 0% | 0% | 100% | 100% |
| 10 dB | 100% | 100% | 81% | 99% | 100% |
| 20 dB | 100% | 100% | 100% | 98% | 100% |

At low SNR noise pulls every C42 towards zero; QPSK and 16QAM then land on 64QAM, so the
64QAM score at low SNR partly reflects that bias rather than discrimination. 16QAM and 64QAM
are the hardest pair: their theoretical C42 values (-0.68 vs -0.619, the constants in
`classify.C42_THEORY`) are the closest of any two classes. This is the classical baseline a
learned classifier should beat.

![modulation](reports/figures/modulation.png)

**End-to-end capture report** on a synthetic SigMF capture (`sdrkit demo-capture`, with known
impairments; command `sdrkit report examples/demo_ofdm --ofdm`). The injected values are the
constants in the `demo-capture` command; the DC offset 0.02 is 20 log10(0.02) = -34.0 dB:

| Quantity | Injected | Reported |
|---|---|---|
| Timing offset | 100 samples | 100 |
| CFO | 3,000 Hz | 2,945 Hz |
| Tone interferer | +1.5 MHz | +1.5 MHz |
| DC offset | 0.02 (-34.0 dB) | -34.7 dB |
| IQ imbalance | 0.5 dB / 2.0 deg | 0.44 dB / 1.46 deg |

The IQ-imbalance estimate is biased here because the tone and DC offset break the estimator's
assumption of a circular, zero-mean signal; it is accurate on clean signals (above).

## Where the numbers come from

Every result above is written to a tracked file by one command. Run from the repository root
after `pip install -e .`; seeds are fixed, so a rerun reproduces the files (floating-point
digits beyond those quoted can differ slightly between platforms).

| README section | Command | Output file |
|---|---|---|
| OFDM CFO and timing (RMSE vs theory, timing within +/-2 samples) | `sdrkit validate` | [reports/results/cfo_timing.csv](reports/results/cfo_timing.csv) |
| OFDM CFO "0.3% of a subcarrier spacing" | derived: `cfo_rmse` at 10 dB x 256 (FFT size) | [reports/results/cfo_timing.csv](reports/results/cfo_timing.csv) |
| EVM (AWGN vs prediction, phase noise) | `sdrkit validate` | [reports/results/evm.csv](reports/results/evm.csv) |
| IQ imbalance mean absolute error | `sdrkit validate`; the MAE is the mean of `abs(gain_db_hat - gain_db)` and `abs(phase_deg_hat - phase_deg)` over the 100 rows | [reports/results/iq_imbalance.csv](reports/results/iq_imbalance.csv) |
| Interference detection table | `sdrkit validate` | [reports/results/cfar.csv](reports/results/cfar.csv) |
| False-alarm calibration table (D15) | `sdrkit validate` | [reports/results/false_alarm.csv](reports/results/false_alarm.csv) |
| Modulation classification table | `sdrkit validate` | [reports/results/modulation.csv](reports/results/modulation.csv) |
| Modulation: theoretical C42 values | constants, not measurements | `C42_THEORY` in [src/sdrkit/classify.py](src/sdrkit/classify.py) |
| End-to-end capture report, "Reported" column | `sdrkit report examples/demo_ofdm --ofdm` (reads the committed capture in `examples/`) | [reports/captures/demo_ofdm_report.json](reports/captures/demo_ofdm_report.json) (same values in [demo_ofdm_report.md](reports/captures/demo_ofdm_report.md)) |
| End-to-end capture report, "Injected" column | `sdrkit demo-capture --out examples/demo_ofdm` (constants in `cli.py`; the timing offset is the 100 leading zero samples) | [examples/demo_ofdm.sigmf-meta](examples/demo_ofdm.sigmf-meta) (description field) and `examples/demo_ofdm.sigmf-data` |

## Problems found while validating

The validation runs caught real errors, which were fixed before the code was published. The
fixed versions are what this repository contains; the earlier versions are not published:

* The first EVM reference ignored the power-normalisation gain of the OFDM generator, which
  produced a false EVM floor at high SNR.
* C42 is not immune to a frequency offset for BPSK: the offset averages E[y^2] to zero and
  BPSK reads as QPSK. The classifier now removes the offset from the y^2 spectral line first.
* A noise-bias correction based on the M2M4 SNR estimator (which assumes constant modulus)
  pushed 16QAM onto QPSK, so it was removed.
* Plain CA-CFAR on the averaged spectrum flagged the edges of the OFDM band as interference;
  greatest-of CFAR fixed it.
* An early version gave the classifier a different processing path for OFDM signals, which
  made the comparison unfair.

## Run it

```bash
pip install -e ".[dev]"
sdrkit validate                                   # experiments -> reports/
sdrkit demo-capture --out examples/demo_ofdm      # synthetic SigMF capture
sdrkit report examples/demo_ofdm --ofdm           # analysis report -> reports/captures/
sdrkit ptp ptp4l.log --limit-ns 1000              # timing log summary
pytest -q                                         # unit tests
```

## Tests

Unit power of every constellation; RRC matched filtering is Nyquist; AWGN hits the requested
SNR; OFDM round trip is exact; CP sync recovers CFO and timing; IQ-imbalance estimation;
greatest-of CFAR window placement (tone found, leakage confined to +/-3 bins, at most one
noise false alarm); C42 values match theory; BPSK with a frequency offset is classified
correctly; SigMF round trip; PTP log parsing and alarm episodes.

## Limitations

* **Synthetic signals only.** No over-the-air or SDR captures yet; real captures will add
  hardware effects (ADC quantisation, AGC, spurs) that these models do not include.
* **OFDM numerology** is a generic 256-point CP-OFDM, not a full 5G NR frame (no SSB, DMRS
  or slot structure).
* **CFO range:** the CP method only resolves offsets within half a subcarrier spacing.
* **PTP monitoring** parses logs; it does not talk to a PTP stack, and its parser is tested
  on lines in the documented log format, not on a live grandmaster.

## References

* J.-J. van de Beek, M. Sandell, P. O. Borjesson, "ML estimation of time and frequency
  offset in OFDM systems," IEEE Trans. Signal Processing, 1997.
* A. Swami, B. M. Sadler, "Hierarchical digital modulation classification using cumulants,"
  IEEE Trans. Communications, 2000.
* SigMF specification: https://github.com/sigmf/SigMF
* linuxptp: https://linuxptp.sourceforge.net

## Authorship

Designed, built and maintained by Harsha Guntaka ([@waveweaver](https://github.com/waveweaver)).
Upstream code, datasets and models are credited in [ATTRIBUTION.md](ATTRIBUTION.md); see also
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

MIT ([LICENSE](LICENSE)).
