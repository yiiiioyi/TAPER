#!/usr/bin/env python3
"""Recompute the success rates of the main results table (Table 3) from results/test_episodes.csv.

usage: python stats/main_table.py

For every policy, prints the success of the frozen policy (Base) and of TAPER on the unshifted level, on the four
shifted levels x0.2, x0.4, y0.2 and y0.4, and, for pi0.5, on the four further levels x0.5, y0.1, y0.3 and y0.5.
"won" and "lost" count the paired episodes (same level, task and initial state) that TAPER turned from failure into
success and from success into failure; p is the exact two-sided sign test on these counts.
Only the Python standard library is needed (Python 3.8 or later).
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

POLICIES = ("OpenVLA-OFT", "pi0.5", "OpenVLA", "SmolVLA")
GROUPS = (("unshifted", ("base",)),
          ("shifted", ("x0.2", "x0.4", "y0.2", "y0.4")),
          ("further", ("x0.5", "y0.1", "y0.3", "y0.5")))


def sign_test(won, lost):
    n = won + lost
    if n == 0:
        return 1.0
    k = min(won, lost)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    path = Path(__file__).resolve().parent.parent / "results" / "test_episodes.csv"
    ep = defaultdict(dict)  # (policy, method) -> {(level, task, init): success}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            ep[(r["policy"], r["method"])][(r["level"], int(r["task"]), int(r["init"]))] = int(r["success"])

    print("%-12s %-10s %-17s %-17s %5s %5s  %s" % ("policy", "levels", "Base", "TAPER", "won", "lost", "p"))
    for pol in POLICIES:
        for name, levels in GROUPS:
            base = {k: v for k, v in ep[(pol, "Base")].items() if k[0] in levels}
            taper = {k: v for k, v in ep[(pol, "TAPER")].items() if k[0] in levels}
            if not base:
                continue
            common = base.keys() & taper.keys()
            won = sum(1 for k in common if taper[k] and not base[k])
            lost = sum(1 for k in common if base[k] and not taper[k])
            cells = ["%d/%d (%.1f%%)" % (sum(d.values()), len(d), 100.0 * sum(d.values()) / len(d))
                     for d in (base, taper)]
            print("%-12s %-10s %-17s %-17s %5d %5d  %.2g" % (pol, name, cells[0], cells[1], won, lost,
                                                           sign_test(won, lost)))


if __name__ == "__main__":
    main()
