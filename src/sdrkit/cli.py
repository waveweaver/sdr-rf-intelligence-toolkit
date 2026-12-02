"""``sdrkit validate | demo-capture | report <capture> | ptp <log>``"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="sdrkit")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="run the estimator validation experiments")
    v.add_argument("--reports", default="reports")
    d = sub.add_parser("demo-capture", help="write a synthetic impaired OFDM capture (SigMF)")
    d.add_argument("--out", default="examples/demo_ofdm")
    r = sub.add_parser("report", help="analyse a SigMF capture")
    r.add_argument("capture")
    r.add_argument("--out", default="reports/captures")
    r.add_argument("--ofdm", action="store_true", help="also run OFDM sync and EVM")
    t = sub.add_parser("ptp", help="summarise a linuxptp log")
    t.add_argument("log")
    t.add_argument("--limit-ns", type=float, default=1000.0)
    a = p.parse_args(argv)

    if a.cmd == "validate":
        from .experiments import run

        run(Path(a.reports))
    elif a.cmd == "demo-capture":
        from . import impairments as I
        from .io import write_sigmf
        from .signals import OfdmConfig, ofdm

        rng = np.random.default_rng(7)
        x, _ = ofdm(OfdmConfig(), 60, rng)
        fs = 7.68e6
        y = I.awgn(I.narrowband_interferer(I.dc_offset(I.iq_imbalance(
            I.cfo(np.r_[np.zeros(100, complex), x], 3e3 / fs), 0.5, 2.0), 0.02), 50 / 256, -18,
            rng), 22, rng)
        write_sigmf(Path(a.out), y, fs, 3.5e9,
                    "SYNTHETIC: CP-OFDM 16QAM, 3 kHz CFO, 0.5 dB / 2 deg IQ imbalance, DC 0.02, "
                    "tone at +1.5 MHz (-18 dB), 22 dB SNR",
                    [{"core:sample_start": 0, "core:comment": "synthetic test capture"}])
        print(f"wrote {a.out}.sigmf-meta/.sigmf-data")
    elif a.cmd == "report":
        from .report import analyse
        from .signals import OfdmConfig

        res = analyse(Path(a.capture), Path(a.out), OfdmConfig() if a.ofdm else None)
        print(json.dumps(res, indent=2))
    elif a.cmd == "ptp":
        from .ptp import parse, summary

        with open(a.log, encoding="utf-8") as f:
            print(json.dumps(summary(parse(f), a.limit_ns), indent=2))


if __name__ == "__main__":
    main()
