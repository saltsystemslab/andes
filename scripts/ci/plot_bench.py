#!/usr/bin/env python3
"""Render ci_bench CSVs into the README result figures.

Reads <outdir>/scaling.csv and <outdir>/spawn.csv and writes
<outdir>/throughput_scaling.png and <outdir>/spawn_throughput.png.
per_op.csv is rendered directly by neu-ci as a markdown table (no plot here).

Usage: plot_bench.py [outdir=bench]
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless cluster node — no display
import matplotlib.pyplot as plt


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def plot_scaling(outdir: Path):
    rows = read_csv(outdir / "scaling.csv")
    n = [float(r["n"]) for r in rows]
    geps = [float(r["geps"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(n, geps, "o-", color="#2b6cb0", linewidth=2, markersize=6)
    ax.set_xscale("log")
    ax.set_xlabel("input elements N")
    ax.set_ylabel("throughput (billion elems / s)")
    ax.set_title("Andes: for_each → transform → reduce throughput vs N")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out = outdir / "throughput_scaling.png"
    fig.savefig(out, dpi=120)
    print(f"[plot] wrote {out}")


def plot_spawn(outdir: Path):
    rows = read_csv(outdir / "spawn.csv")
    fanout = [float(r["fanout"]) for r in rows]
    mtps = [float(r["mtasks_per_s"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(fanout, mtps, "s-", color="#276749", linewidth=2, markersize=6)
    ax.set_xscale("log")
    ax.set_xlabel("for_each fan-out (tasks spawned)")
    ax.set_ylabel("spawn throughput (M tasks / s)")
    ax.set_title("Andes: device-side task spawn rate vs fan-out")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out = outdir / "spawn_throughput.png"
    fig.savefig(out, dpi=120)
    print(f"[plot] wrote {out}")


def main():
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "bench")
    plot_scaling(outdir)
    plot_spawn(outdir)


if __name__ == "__main__":
    main()
