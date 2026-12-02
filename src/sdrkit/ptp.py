"""Monitoring for linuxptp (ptp4l / phc2sys) logs.

ptp4l prints servo lines such as
    ptp4l[1234.567]: master offset        -12 s2 freq   +3456 path delay       789
(older versions) or "rms 15 max 30 freq -1234 +/- 8 delay 812 +/- 2" in summary mode, and
phc2sys prints "phc2sys[...]: CLOCK_REALTIME phc offset  -5 s2 freq  -1200 delay 400".
This module parses those lines and reports offset statistics, time in the locked servo state
(s2) and alarms against an offset limit. The limit is a parameter chosen for the deployment;
nothing here claims compliance with a particular timing standard.

Parsing is checked against log lines written in that format; it has not been run against a
live PTP grandmaster.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_OFFSET = re.compile(
    r"^(?P<prog>ptp4l|phc2sys)\[(?P<ts>[\d.]+)\]:.*?offset\s+(?P<off>[-+]?\d+)\s+s(?P<state>\d)"
    r"\s+freq\s+(?P<freq>[-+]?\d+)(?:\s+(?:path\s+)?delay\s+(?P<delay>[-+]?\d+))?")
_RMS = re.compile(
    r"^(?P<prog>ptp4l|phc2sys)\[(?P<ts>[\d.]+)\]:.*?rms\s+(?P<rms>\d+)\s+max\s+(?P<max>\d+)"
    r"\s+freq\s+(?P<freq>[-+]?\d+)\s+\+/-\s+\d+(?:\s+delay\s+(?P<delay>\d+)\s+\+/-\s+\d+)?")


@dataclass
class PtpSample:
    prog: str
    t: float
    offset_ns: float
    servo_state: int | None
    freq_ppb: float
    delay_ns: float | None


def parse(lines) -> list[PtpSample]:
    out = []
    for line in lines:
        line = line.strip()
        if m := _OFFSET.match(line):
            out.append(PtpSample(m["prog"], float(m["ts"]), float(m["off"]), int(m["state"]),
                                 float(m["freq"]), float(m["delay"]) if m["delay"] else None))
        elif m := _RMS.match(line):
            out.append(PtpSample(m["prog"], float(m["ts"]), float(m["rms"]), None,
                                 float(m["freq"]), float(m["delay"]) if m["delay"] else None))
    return out


def summary(samples: list[PtpSample], limit_ns: float, prog: str = "ptp4l") -> dict:
    s = [x for x in samples if x.prog == prog]
    if not s:
        return {"samples": 0}
    off = np.array([x.offset_ns for x in s])
    locked = [x for x in s if x.servo_state == 2]
    viol = np.abs(off) > limit_ns
    # alarm windows: maximal runs of consecutive violations
    runs, cur = [], 0
    for v in viol:
        cur = cur + 1 if v else 0
        if cur == 1:
            runs.append(1)
        elif cur > 1:
            runs[-1] = cur
    return {"samples": len(s), "duration_s": s[-1].t - s[0].t,
            "offset_mean_ns": float(off.mean()), "offset_rms_ns": float(np.sqrt((off ** 2).mean())),
            "offset_max_abs_ns": float(np.abs(off).max()),
            "locked_share": len(locked) / len(s), "violations": int(viol.sum()),
            "alarm_episodes": len(runs), "longest_alarm_samples": max(runs, default=0)}
