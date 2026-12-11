#!/usr/bin/env python3
"""Tableau Markdown : meilleure configuration de chaque implémentation par N (pour REPORT.md).

    python3 scripts/summarize_results.py results/team42.csv [--n 1024]
"""
import argparse
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    df = pd.read_csv(a.csv, comment="#")
    bad = df[(df["check"] == "FAILED") | (df["status"] != "OK")]
    if not bad.empty:
        print("ATTENTION — mesures FAILED pour :", sorted(set(bad["kernel"])), file=sys.stderr)
    df = df[(df["status"] == "OK") & (df["check"] != "FAILED")]
    if a.n:
        df = df[df["n"] == a.n]
    if df.empty:
        sys.exit("Aucune donnée exploitable.")
    best = df.loc[df.groupby(["kernel", "n"])["ms_total"].idxmin()].sort_values(["n", "step", "kernel"])
    cols = ["kernel", "n", "block", "threads", "ms_total", "ms_kernel", "gflops", "pct_peak_gflops", "speedup", "check"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    for _, r in best.iterrows():
        print("| " + " | ".join("" if pd.isna(r[c]) else (f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c])) for c in cols) + " |")


if __name__ == "__main__":
    main()
