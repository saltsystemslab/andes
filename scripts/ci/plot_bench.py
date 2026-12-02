#!/usr/bin/env python3
"""Turn the nightly ci_bench CSVs into the README figures and tables.

Inputs (in <outdir>, default bench):
  ops.csv        every operator x size, with its baseline   (ci_bench)
  scaling.csv    for_each -> transform -> reduce vs N         (ci_bench)
  spawn.csv      spawn rate vs fan-out                        (ci_bench)

History (in <history>, default results/; committed on main by neu-ci with the
README): ops_history.csv gains tonight's rows (one run
per sha+date; a re-run replaces it), and feed the trend chart and the
"vs last run" columns.

Outputs (in <outdir>):
  op_summary.csv          README table: each operator at its largest size
  ops_targets.png         % of baseline per operator, worst first
  ops_scaling.png         throughput vs size per operator, Andes vs baseline
  ops_trend.png           % of baseline per operator over recent nights
  throughput_scaling.png / spawn_throughput.png   (unchanged legacy figures)

Usage: plot_bench.py [outdir] [--history DIR] [--sha SHA]
"""
import argparse
import csv
import datetime as dt
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless cluster node
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: E402

# Reference palette (light surface): one categorical hue for Andes, neutral
# gray for the baseline, and the reserved status steps for the target tiers.
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
ANDES = "#257de0"
BASE = "#666666"
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
})


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def human(n):
    n = int(n)
    for unit, div in (("G", 1 << 30), ("M", 1 << 20), ("K", 1 << 10)):
        if n >= div and n % div == 0:
            return f"{n // div}{unit}"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1000:
        return f"{n / 1e3:.0f}K"
    return str(n)


def tier(pct):
    return GOOD if pct >= 90 else WARN if pct >= 50 else CRIT


# ── history ────────────────────────────────────────────────────────────────
def update_history(path, header, new_rows, sha, date):
    """Append tonight's rows; a re-run of the same sha on the same date replaces it."""
    old = [r for r in read_csv(path) if not (r.get("sha") == sha and r.get("date") == date)]
    rows = [[r.get(h, "") for h in header] for r in old] + new_rows
    write_csv(path, header, rows)
    return [dict(zip(header, r)) for r in rows]


def previous(history, key_fields, key, field, sha, date):
    """The latest value of `field` for `key` from a run other than tonight's."""
    best = None
    for r in history:
        if tuple(r[k] for k in key_fields) != key or (r["sha"] == sha and r["date"] == date):
            continue
        if best is None or r["date"] >= best["date"]:
            best = r
    return fnum(best[field]) if best else None


# ── operators ──────────────────────────────────────────────────────────────
def largest(rows):
    """Each operator's row at its largest size, in first-seen order."""
    out = {}
    for r in rows:
        if r["op"] not in out or int(r["n"]) > int(out[r["op"]]["n"]):
            out[r["op"]] = r
    return list(out.values())


def op_summary(outdir, top, hist, sha, date):
    rows = []
    with_base = sorted([r for r in top if fnum(r["pct_of_baseline"]) is not None],
                       key=lambda r: fnum(r["pct_of_baseline"]))
    without = [r for r in top if fnum(r["pct_of_baseline"]) is None]
    for r in with_base + without:
        prev = previous(hist, ("op", "n"), (r["op"], r["n"]), "melems_per_s", sha, date)
        cur = fnum(r["melems_per_s"])
        delta = f"{(cur / prev - 1) * 100:+.0f}%" if prev else ""
        pct = fnum(r["pct_of_baseline"])
        rows.append([r["op"], r["family"], human(r["n"]), f"{cur:,.0f}",
                     r["baseline"] or "-", f"{pct:.0f}%" if pct is not None else "-",
                     delta, r["check"]])
    write_csv(outdir / "op_summary.csv",
              ["op", "family", "n", "Melem/s", "baseline", "% of baseline", "vs last run", "check"], rows)


def plot_targets(outdir, top):
    rs = sorted([r for r in top if fnum(r["pct_of_baseline"]) is not None],
                key=lambda r: fnum(r["pct_of_baseline"]), reverse=True)
    if not rs:
        return
    pct = [fnum(r["pct_of_baseline"]) for r in rs]
    lab = [f"{r['op']}  ({human(r['n'])})" + ("  ⚠ wrong result" if r["check"] != "ok" else "") for r in rs]
    fig, ax = plt.subplots(figsize=(7.6, 0.32 * len(rs) + 1.4))
    y = range(len(rs))
    ax.barh(y, pct, height=0.62, color=[tier(p) for p in pct], edgecolor=SURFACE, linewidth=2)
    xmax = max(110, max(pct) * 1.18)
    for i, (p, r) in enumerate(zip(pct, rs)):
        ax.text(p + xmax * 0.01, i, f"{p:.0f}%  vs {r['baseline']}", va="center", fontsize=8, color=TEXT2)
    ax.axvline(100, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(100, -0.9, " parity", color=TEXT2, fontsize=8, va="center")
    ax.set_yticks(list(y), lab)
    ax.set_xlim(0, xmax * 1.35)
    ax.set_xlabel("Andes speed as % of the baseline  (baseline time / Andes time)")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-1.3, len(rs) - 0.4)
    ax.set_title("Each operator at its largest size, furthest behind its baseline at the top",
                 loc="left", fontsize=9, pad=18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GOOD, WARN, CRIT)]
    ax.legend(handles, ["≥ 90%", "50–90%", "< 50%"], loc="lower right", bbox_to_anchor=(1.0, 1.0),
              ncol=3, frameon=False, fontsize=8, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(outdir / "ops_targets.png", dpi=130)
    plt.close(fig)


def plot_scaling_grid(outdir, rows):
    by = defaultdict(list)
    for r in rows:
        by[r["op"]].append(r)
    ops = [op for op in by if len(by[op]) > 1]   # a single size (launch_overhead) is not a curve
    if not ops:
        return
    cols = 4
    nrow = math.ceil(len(ops) / cols)
    fig, axes = plt.subplots(nrow, cols, figsize=(11, 2.3 * nrow + 0.6), squeeze=False)
    for ax, op in zip(axes.flat, ops):
        rs = sorted(by[op], key=lambda r: int(r["n"]))
        x = [int(r["n"]) for r in rs]
        ax.plot(x, [fnum(r["melems_per_s"]) for r in rs], "-o", color=ANDES, linewidth=2, markersize=4,
                label="Andes")
        bx = [(int(r["n"]), fnum(r["elems"]) / (fnum(r["baseline_ms"]) * 1e3)) for r in rs if fnum(r["baseline_ms"])]
        if bx:
            ax.plot([p[0] for p in bx], [p[1] for p in bx], "--", color=BASE, linewidth=1.5,
                    marker="s", markersize=3.5, label=rs[0]["baseline"])
        bad = [r for r in rs if r["check"] != "ok"]
        if bad:
            ax.set_title(f"{op} ⚠ wrong", color=CRIT)
        else:
            ax.set_title(op)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [human(v) for v in x])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.legend(frameon=False, fontsize=7, loc="best")
    for ax in list(axes.flat)[len(ops):]:
        ax.axis("off")
    fig.suptitle("Throughput vs input size (M elements/s): Andes solid, baseline dashed",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(outdir / "ops_scaling.png", dpi=110)
    plt.close(fig)


def plot_trend(outdir, hist, top, nights=60):
    keys = [(r["op"], r["n"]) for r in top if fnum(r["pct_of_baseline"]) is not None]
    dates = sorted({r["date"] for r in hist})[-nights:]
    if not keys or not dates:
        return
    series = defaultdict(dict)
    for r in hist:
        k = (r["op"], r["n"])
        if k in keys and r["date"] in dates and fnum(r["pct_of_baseline"]) is not None:
            series[k][r["date"]] = fnum(r["pct_of_baseline"])
    cols = 4
    nrow = math.ceil(len(keys) / cols)
    fig, axes = plt.subplots(nrow, cols, figsize=(11, 1.9 * nrow + 0.6), squeeze=False, sharex=True)
    idx = {d: i for i, d in enumerate(dates)}
    for ax, k in zip(axes.flat, keys):
        pts = sorted(series[k].items())
        xs = [idx[d] for d, _ in pts]
        ys = [v for _, v in pts]
        ax.plot(xs, ys, "-o", color=ANDES, linewidth=2, markersize=3)
        ax.axhline(100, color=TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
        if ys:
            ax.annotate(f"{ys[-1]:.0f}%", (xs[-1], ys[-1]), textcoords="offset points", xytext=(4, 0),
                        fontsize=7, color=TEXT2, va="center")
        ax.set_title(f"{k[0]} ({human(k[1])})", fontsize=9)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-0.5, len(dates) - 0.5)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    last = axes.flat[0]
    last.set_xticks([0, len(dates) - 1], [dates[0][5:], dates[-1][5:]])
    fig.suptitle(f"% of baseline per night ({dates[0]} to {dates[-1]}, {len(dates)} runs)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(outdir / "ops_trend.png", dpi=110)
    plt.close(fig)


# ── legacy figures ─────────────────────────────────────────────────────────
def plot_line(outdir, csv_name, xk, yk, xlabel, ylabel, title, png):
    rows = read_csv(outdir / csv_name)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot([float(r[xk]) for r in rows], [float(r[yk]) for r in rows], "o-", color=ANDES,
            linewidth=2, markersize=6)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outdir / png, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", nargs="?", default="bench")
    ap.add_argument("--history", default="results")
    ap.add_argument("--sha", default="local")
    a = ap.parse_args()
    outdir, hist_dir = Path(a.outdir), Path(a.history)
    hist_dir.mkdir(parents=True, exist_ok=True)
    date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    sha = a.sha[:8]

    rows = read_csv(outdir / "ops.csv")
    if rows:
        top = largest(rows)
        header = ["date", "sha", "op", "n", "ms", "melems_per_s", "baseline", "pct_of_baseline", "check"]
        hist = update_history(hist_dir / "ops_history.csv", header,
                              [[date, sha] + [r[h] for h in header[2:]] for r in top], sha, date)
        op_summary(outdir, top, hist, sha, date)
        plot_targets(outdir, top)
        plot_scaling_grid(outdir, rows)
        plot_trend(outdir, hist, top)

    plot_line(outdir, "scaling.csv", "n", "geps", "input elements N", "throughput (billion elems / s)",
              "Andes: for_each → transform → reduce throughput vs N", "throughput_scaling.png")
    plot_line(outdir, "spawn.csv", "fanout", "mtasks_per_s", "for_each fan-out (tasks spawned)",
              "spawn throughput (M tasks / s)", "Andes: device-side task spawn rate vs fan-out",
              "spawn_throughput.png")
    for p in sorted(outdir.glob("*.png")):
        print(f"[plot] wrote {p}")


if __name__ == "__main__":
    main()
