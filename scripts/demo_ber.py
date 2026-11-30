"""Simulate BER curves and save docs/ber_curves.png and docs/ber_results.csv.

Run from the repository root:  python scripts/demo_ber.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from viterbi import theory  # noqa: E402
from viterbi.ber import simulate  # noqa: E402

MAX_BITS = 20_000_000
MIN_ERRORS = 500


def main():
    rng = np.random.default_rng(2024)
    grid = {
        "uncoded": np.arange(0.0, 8.01, 1.0),
        "hard": np.arange(0.0, 6.51, 0.5),
        "soft": np.arange(0.0, 4.51, 0.5),
    }
    rows = []
    results = {}
    for mode, ebn0s in grid.items():
        pts = []
        for e in ebn0s:
            pt = simulate(mode, float(e), rng, max_bits=MAX_BITS, min_errors=MIN_ERRORS)
            pts.append(pt)
            rows.append((mode, pt.ebn0_db, pt.bits, pt.errors, pt.ber))
            print(f"{mode:8s} Eb/N0={pt.ebn0_db:4.1f} dB  bits={pt.bits:8d}  "
                  f"errors={pt.errors:6d}  BER={pt.ber:.3e}", flush=True)
        results[mode] = pts

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    with open(docs / "ber_results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mode", "ebn0_db", "bits", "errors", "ber"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.1f}", r[2], r[3], f"{r[4]:.4e}"])

    x = np.linspace(0, 8, 161)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.semilogy(x, theory.ber_uncoded_bpsk(x), "k-", lw=1.2, label="Uncoded BPSK, theory")
    xs = np.linspace(2.5, 8, 111)
    ax.semilogy(xs, theory.union_bound_soft(xs), "C2--", lw=1, label="Soft union bound (d<=30)")
    xh = np.linspace(4.0, 8, 81)
    ax.semilogy(xh, theory.union_bound_hard(xh), "C1--", lw=1, label="Hard union bound (d<=30)")
    style = {"uncoded": ("ko", "Uncoded BPSK, simulated"),
             "hard": ("C1s-", "K=7 hard-decision Viterbi"),
             "soft": ("C2^-", "K=7 soft-decision Viterbi")}
    for mode, pts in results.items():
        e = np.array([p.ebn0_db for p in pts if p.errors > 0])
        b = np.array([p.ber for p in pts if p.errors > 0])
        fmt, label = style[mode]
        ax.semilogy(e, b, fmt, ms=5, label=label, fillstyle="none" if mode == "uncoded" else "full")
    ax.set_xlim(0, 8)
    ax.set_ylim(1e-7, 0.5)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_title("Rate-1/2 K=7 (171,133) convolutional code over BPSK/AWGN")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(docs / "ber_curves.png", dpi=130)
    print(f"saved {docs / 'ber_curves.png'}")


if __name__ == "__main__":
    main()
