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
| Greatest-of CFAR on averaged spectrum | 6% | 81% | 100% | 100% | 100% |

Averaging the spectrum before CFAR detects tones 10-15 dB weaker. Measured false-alarm rate
of the averaged detector: 0.01-0.04% per bin.

**Modulation classification** (C42 cumulant, 100 trials per cell, random CFO up to 1e-3
cycles/sample, identical processing for every signal):

| SNR | BPSK | QPSK | 16QAM | 64QAM | OFDM |
|---|---|---|---|---|---|
| 0 dB | 100% | 0% | 0% | 100% | 100% |
| 10 dB | 100% | 100% | 81% | 99% | 100% |
| 20 dB | 100% | 100% | 100% | 98% | 100% |

At low SNR noise pulls every C42 towards zero; QPSK and 16QAM then land on 64QAM, so the
64QAM score at low SNR partly reflects that bias rather than discrimination. 16QAM and 64QAM
(C42 of -0.68 vs -0.62) are the hardest pair. This is the classical baseline a learned
classifier should beat.

![modulation](reports/figures/modulation.png)

**End-to-end capture report** on a synthetic SigMF capture (`sdrkit demo-capture`, with known
impairments; command `sdrkit report examples/demo_ofdm --ofdm`):

| Quantity | Injected | Reported |
|---|---|---|
| Timing offset | 100 samples | 100 |
| CFO | 3,000 Hz | 2,945 Hz |
| Tone interferer | +1.5 MHz | +1.5 MHz |
| DC offset | 0.02 (-34.0 dB) | -34.7 dB |
| IQ imbalance | 0.5 dB / 2.0 deg | 0.44 dB / 1.46 deg |

The IQ-imbalance estimate is biased here because the tone and DC offset break the estimator's
assumption of a circular, zero-mean signal; it is accurate on clean signals (above).

## Problems found while validating

The validation runs caught real errors, which were fixed and are kept in the history:

* The first EVM reference ignored the power-normalisation gain of the OFDM generator, which
  produced a false 19% EVM floor.
* C42 is not immune to a frequency offset for BPSK: the offset averages E[y^2] to zero and
  BPSK reads as QPSK. The classifier now removes the offset from the y^2 spectral line first.
* A noise-bias correction based on the M2M4 SNR estimator (which assumes constant modulus)
  pushed 16QAM onto QPSK, so it was removed.
* Plain CA-CFAR on the averaged spectrum flagged the edges of the OFDM band (7.7% false
  alarms per bin); greatest-of CFAR fixed it.
* An early version gave the classifier a different processing path for OFDM signals, which
  made the comparison unfair.

## Run it

```bash
pip install -e ".[dev]"
sdrkit validate                                   # experiments -> reports/
sdrkit demo-capture --out examples/demo_ofdm      # synthetic SigMF capture
sdrkit report examples/demo_ofdm --ofdm           # analysis report -> reports/captures/
sdrkit ptp ptp4l.log --limit-ns 1000              # timing log summary
pytest -q                                         # 11 tests
```

`sdrkit validate` takes about a minute on a laptop CPU.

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

## License

MIT ([LICENSE](LICENSE)).
