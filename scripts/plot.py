#!/usr/bin/env python3
"""Trace les résultats du CSV écrit par bench.sh / bench_attention.

    python3 scripts/plot.py results/team42.csv            -> results/team42_figs/*.png
    python3 scripts/plot.py results/team42.csv -o figs    -> figs/*.png

Figures (ignorées avec un message si les données manquent) :
    time_vs_n.png          temps total (avec transferts) vs N, meilleure configuration par version
    kernel_time_vs_n.png   temps des kernels seuls vs N
    gflops_vs_n.png        GFLOP/s vs N, avec le pic FP32 du GPU (ligne « # gpu=... » du CSV)
    speedup_vs_n.png       speedup par rapport à cpu_seq
    breakdown.png          alloc / H2D / kernels / D2H à N fixé (--n-focus)
    block_influence.png    influence de la tuile (8/16/32)
    threads_influence.png  influence des threads par bloc
    optimization_impact.png  gain de chaque version par rapport à cuda_v1_baseline
Seules les mesures PASSED ou UNCHECKED sont tracées ; les FAILED sont signalées sur stderr.
Nécessite pandas et matplotlib.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def load(path):
    """Retourne (infos GPU, DataFrame des mesures exploitables)."""
    info = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                for item in line[1:].strip().split(","):
                    key, _, value = item.partition("=")
                    info[key.strip()] = value.strip()
    df = pd.read_csv(path, comment="#")
    failed = df[(df["check"] == "FAILED") | (df["status"] != "OK")]
    if not failed.empty:
        print("[attention] mesures FAILED ignorées :", sorted(set(failed["kernel"])), file=sys.stderr)
    df = df[(df["status"] == "OK") & (df["check"] != "FAILED")].copy()
    if df.empty:
        raise SystemExit("Aucune mesure exploitable (toutes les implémentations étaient-elles des squelettes ?).")
    unchecked = (df["check"] == "UNCHECKED").sum()
    if unchecked:
        print(f"[info] {unchecked} mesure(s) non vérifiée(s) (n > --check-max-n)", file=sys.stderr)
    return info, df


def best(df, metric):
    return df.loc[df.groupby(["kernel", "n", "d"])[metric].idxmin()]


def save(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(outdir / name, dpi=150)
    plt.close(fig)
    print("écrit", outdir / name)


def line_plot(df, metric, by, ylabel, title, name, outdir, logy=True, hline=None, hlabel=None):
    b = best(df, by)
    fig, ax = plt.subplots(figsize=(8, 5))
    for kernel, g in b.groupby("kernel"):
        g = g.sort_values("n")
        ax.plot(g["n"], g[metric], marker="o", label=kernel)
    if hline:
        ax.axhline(hline, color="grey", linestyle=":", label=hlabel)
    ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("longueur de séquence N")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize="small")
    save(fig, outdir, name)


def breakdown(df, n, outdir):
    gpu = df[(df["backend"] == "cuda") & (df["n"] == n)]
    if gpu.empty:
        print(f"[ignoré] breakdown : pas de données GPU pour N={n}")
        return
    b = best(gpu, "ms_total").sort_values("step")
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = [0.0] * len(b)
    for col, lab in (("ms_alloc", "allocation"), ("ms_h2d", "H2D"), ("ms_kernel", "kernels"), ("ms_d2h", "D2H")):
        vals = b[col].fillna(0).tolist()
        ax.bar(b["kernel"], vals, bottom=bottom, label=lab)
        bottom = [x + v for x, v in zip(bottom, vals)]
    ax.set_ylabel("ms (médiane)")
    ax.set_title(f"Décomposition du temps GPU (N={n})")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    save(fig, outdir, "breakdown.png")


def influence(df, col, xlabel, name, n, outdir):
    sub = df[(df["backend"] == "cuda") & (df[col] > 0) & (df["n"] == n)]
    if sub.empty or sub[col].nunique() < 2:
        print(f"[ignoré] {name} : une seule valeur de {col} (relancer bench.sh avec plusieurs valeurs)")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for kernel, g in sub.groupby("kernel"):
        agg = g.groupby(col)["ms_kernel"].min().sort_index()
        ax.plot(agg.index, agg.values, marker="o", label=kernel)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("temps kernels (ms, meilleur des autres paramètres)")
    ax.set_title(f"Influence de : {xlabel} (N={n})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize="small")
    save(fig, outdir, name)


def optimization_impact(df, n, outdir):
    gpu = df[(df["backend"] == "cuda") & (df["n"] == n)]
    if "cuda_v1_baseline" not in set(gpu["kernel"]):
        print("[ignoré] optimization_impact : cuda_v1_baseline absent")
        return
    b = best(gpu, "ms_kernel").sort_values("step")
    base = float(b[b["kernel"] == "cuda_v1_baseline"]["ms_kernel"].iloc[0])
    gain = base / b["ms_kernel"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(b["kernel"], gain)
    ax.axhline(1.0, color="grey", linestyle="--")
    for i, v in enumerate(gain):
        ax.text(i, v, f"{v:.2f}x", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("speedup des kernels vs cuda_v1_baseline")
    ax.set_title(f"Impact de chaque optimisation (N={n})")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    save(fig, outdir, "optimization_impact.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="CSV écrit par bench.sh")
    ap.add_argument("-o", "--output", help="dossier de sortie (défaut : <csv>_figs)")
    ap.add_argument("--n-focus", type=int, default=None, help="N des figures à N fixé (défaut : plus grand N)")
    a = ap.parse_args()

    info, df = load(a.csv)
    outdir = Path(a.output) if a.output else Path(a.csv).with_suffix("").parent / (Path(a.csv).stem + "_figs")
    outdir.mkdir(parents=True, exist_ok=True)
    n = a.n_focus or int(df["n"].max())
    gpu = info.get("gpu", "GPU")
    peak = float(info["peak_gflops"]) if info.get("peak_gflops") else None

    line_plot(df, "ms_total", "ms_total", "temps total (ms)", f"Temps total, transferts inclus — {gpu}", "time_vs_n.png", outdir)
    line_plot(df, "ms_kernel", "ms_kernel", "temps des kernels (ms)", f"Calcul seul — {gpu}", "kernel_time_vs_n.png", outdir)
    line_plot(df, "gflops_kernel", "ms_kernel", "GFLOP/s (kernels)", f"Débit de calcul — {gpu}", "gflops_vs_n.png", outdir,
              logy=True, hline=peak, hlabel="pic FP32")
    if df["speedup"].notna().any():
        line_plot(df, "speedup", "ms_total", "speedup vs cpu_seq", "Accélération par rapport au CPU séquentiel",
                  "speedup_vs_n.png", outdir, hline=1.0, hlabel="CPU")
    else:
        print("[ignoré] speedup_vs_n : cpu_seq absent des données")
    breakdown(df, n, outdir)
    influence(df, "block", "taille de tuile", "block_influence.png", n, outdir)
    influence(df, "threads", "threads par bloc", "threads_influence.png", n, outdir)
    optimization_impact(df, n, outdir)
    print(f"Terminé : {outdir}/")


if __name__ == "__main__":
    main()
