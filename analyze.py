"""Tables and figures from results/results.csv.

    python analyze.py

Writes
  results/summary_main.csv        mean, std, n of test accuracy per (method, budget)
  results/summary_extra_lr.csv    fine-tuning with large backbone lrs
  results/summary_backbone.csv    ResNet-18 vs MobileNetV2
  results/tables.md               the same, as Markdown tables (copied into the report)
  figures/fig1_accuracy_vs_labels.png
  figures/fig2_backbone_lr.png
  figures/fig3_backbone_ablation.png
  figures/fig4_gaps.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = "results/results.csv"
FIG = "figures"
COLORS = {"scratch": "#d62728", "frozen": "#1f77b4", "finetune": "#2ca02c"}
LABELS = {"scratch": "From scratch", "frozen": "Frozen backbone + new head",
          "finetune": "Full fine-tuning (2 learning rates)"}
ORDER = ["scratch", "frozen", "finetune"]


def summarize(df, keys):
    g = df.groupby(keys)["test_acc"]
    s = g.agg(["mean", "std", "count"]).reset_index()
    s["mean"] *= 100
    s["std"] *= 100
    return s


def fmt(m, s):
    return f"{m:.1f} ± {s:.1f}" if not np.isnan(s) else f"{m:.1f}"


def table_main(s):
    budgets = sorted(s["budget"].unique())
    lines = ["| Labels / class | " + " | ".join(LABELS[m].split(" (")[0] for m in ORDER) + " | FT − frozen | FT − scratch |",
             "|---|" + "---|" * (len(ORDER) + 2)]
    for b in budgets:
        cell, means = [], {}
        for m in ORDER:
            r = s[(s.budget == b) & (s.method == m)]
            if len(r):
                means[m] = r["mean"].iloc[0]
                cell.append(fmt(r["mean"].iloc[0], r["std"].iloc[0]))
            else:
                cell.append("–")
        d1 = f"{means['finetune'] - means['frozen']:+.1f}" if {"finetune", "frozen"} <= set(means) else "–"
        d2 = f"{means['finetune'] - means['scratch']:+.1f}" if {"finetune", "scratch"} <= set(means) else "–"
        lines.append(f"| {b} (n = {10 * b}) | " + " | ".join(cell) + f" | {d1} | {d2} |")
    return "\n".join(lines)


def fig_main(s, n_seeds):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in ORDER:
        r = s[s.method == m].sort_values("budget")
        ax.plot(r["budget"], r["mean"], "o-", color=COLORS[m], label=LABELS[m], lw=2)
        ax.fill_between(r["budget"], r["mean"] - r["std"], r["mean"] + r["std"], color=COLORS[m], alpha=0.18)
    ax.set_xscale("log")
    b = sorted(s["budget"].unique())
    ax.set_xticks(b)
    ax.set_xticklabels([str(x) for x in b])
    ax.set_xlabel("Labelled training examples per class (log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"EuroSAT RGB, ResNet-18 (mean ± std over {n_seeds} seeds)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_accuracy_vs_labels.png"), dpi=200)
    plt.close(fig)


def fig_gaps(diff):
    """Paired (same seed) differences of test accuracy, mean +- std over seeds."""
    g = diff.groupby("budget").agg(["mean", "std"])
    b = g.index.values
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for col, mk, c, lab in (("ft_minus_scratch", "o", "#9467bd", "Fine-tuning − scratch  (value of pretraining)"),
                            ("frozen_minus_scratch", "^", "#8c564b", "Frozen − scratch  (value of frozen ImageNet features)"),
                            ("ft_minus_frozen", "s", "#ff7f0e", "Fine-tuning − frozen  (value of adapting the backbone)")):
        ax.errorbar(b, g[(col, "mean")], yerr=g[(col, "std")].fillna(0), fmt=mk + "-", color=c, lw=2,
                    capsize=3, label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(b)
    ax.set_xticklabels([str(x) for x in b])
    ax.set_xlabel("Labelled training examples per class (log scale)")
    ax.set_ylabel("Test accuracy difference (pp)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_gaps.png"), dpi=200)
    plt.close(fig)


def crossover(diff, col):
    """Least-squares fit  gap = a + b * log10(k)  over all (budget, seed) pairs, and
    the budget k* where the fitted gap reaches 0 (an extrapolation if k* > 500)."""
    d = diff[col].reset_index()
    x, y = np.log10(d["budget"].values.astype(float)), d[col].values
    b, a = np.polyfit(x, y, 1)
    k_star = 10 ** (-a / b) if b < 0 else float("inf")
    return a, b, k_star


def main():
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")      # Windows consoles default to cp1252
    except Exception:
        pass
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv(CSV)
    md = []

    # ---- tuning (validation only)
    tune = df[df.stage == "tune"].copy()
    if len(tune):
        tune["best_val_acc"] *= 100
        md.append("## Tuning (validation accuracy, budget %d / class, seed %d)\n" %
                  (tune.budget.iloc[0], tune.seed.iloc[0]))
        md.append("| Method | lr (head / all) | lr backbone | Val. acc (%) |\n|---|---|---|---|")
        for _, r in tune.iterrows():
            lb = "" if pd.isna(r.lr_backbone) else f"{r.lr_backbone:g}"
            md.append(f"| {r.method} | {r.lr:g} | {lb} | {r.best_val_acc:.1f} |")
        md.append("")

    # ---- main result
    main_df = df[df.stage == "main"]
    if len(main_df):
        s = summarize(main_df, ["method", "budget"])
        s.to_csv("results/summary_main.csv", index=False)
        n_seeds = main_df.seed.nunique()
        md.append(f"## Main result: test accuracy (%), mean ± std over {n_seeds} seeds\n")
        md.append(table_main(s))
        md.append("")
        fig_main(s, n_seeds)
        # paired differences (same seed = same labelled images), for the discussion
        piv = main_df.pivot_table(index=["budget", "seed"], columns="method", values="test_acc") * 100
        diff = pd.DataFrame({"ft_minus_frozen": piv["finetune"] - piv["frozen"],
                             "ft_minus_scratch": piv["finetune"] - piv["scratch"],
                             "frozen_minus_scratch": piv["frozen"] - piv["scratch"]}).dropna()
        fig_gaps(diff)
        md.append("## Log-linear fit of the gaps:  gap = a + b log10(labels per class)\n")
        md.append("| Gap | a (pp) | b (pp per decade) | gap = 0 at k* labels / class |\n|---|---|---|---|")
        for col in ("ft_minus_scratch", "frozen_minus_scratch", "ft_minus_frozen"):
            a, b, k = crossover(diff, col)
            md.append(f"| {col} | {a:.1f} | {b:+.1f} | " + (f"{k:,.0f}" if np.isfinite(k) else "never (gap grows)") + " |")
        md.append("")
        dsum = diff.groupby("budget").agg(["mean", "std"]).round(2)
        dsum.to_csv("results/summary_paired_differences.csv")
        md.append("## Paired differences per seed (pp), mean / std\n")
        md.append("```\n" + dsum.to_string() + "\n```\n")
        t = main_df.groupby("method")["minutes"].mean()
        md.append("Mean wall-clock minutes per run: " +
                  ", ".join(f"{m} {t[m]:.2f}" for m in ORDER if m in t) + "\n")

    # ---- extra: backbone lr too large
    ex = df[df.stage == "extra_lr"]
    if len(ex) and len(main_df):
        base = main_df[main_df.method == "finetune"][["budget", "seed", "lr_backbone", "test_acc"]]
        base = base[base.budget.isin(ex.budget.unique()) & base.seed.isin(ex.seed.unique())]
        allft = pd.concat([base, ex[["budget", "seed", "lr_backbone", "test_acc"]]])
        sfro = summarize(main_df[(main_df.method == "frozen") & main_df.budget.isin(ex.budget.unique())
                                 & main_df.seed.isin(ex.seed.unique())], ["budget"])
        s2 = summarize(allft, ["budget", "lr_backbone"])
        s2.to_csv("results/summary_extra_lr.csv", index=False)
        md.append(f"## Extra: fine-tuning with larger backbone learning rates (test %, {ex.seed.nunique()} seeds)\n")
        lrs = sorted(s2.lr_backbone.unique())
        md.append("| Labels / class | " + " | ".join(f"lr_b = {l:g}" for l in lrs) + " | frozen (ref.) |")
        md.append("|---|" + "---|" * (len(lrs) + 1))
        for b in sorted(s2.budget.unique()):
            cells = []
            for l in lrs:
                r = s2[(s2.budget == b) & (s2.lr_backbone == l)]
                cells.append(fmt(r["mean"].iloc[0], r["std"].iloc[0]) if len(r) else "–")
            fr = sfro[sfro.budget == b]
            cells.append(fmt(fr["mean"].iloc[0], fr["std"].iloc[0]) if len(fr) else "–")
            md.append(f"| {b} | " + " | ".join(cells) + " |")
        md.append("")
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        cmap = plt.get_cmap("viridis")
        for i, b in enumerate(sorted(s2.budget.unique())):
            r = s2[s2.budget == b].sort_values("lr_backbone")
            c = cmap(i / max(1, len(s2.budget.unique()) - 1) * 0.85)
            ax.errorbar(r.lr_backbone, r["mean"], yerr=r["std"].fillna(0), fmt="o-", color=c, lw=2,
                        capsize=3, label=f"{b} labels / class")
            fr = sfro[sfro.budget == b]
            if len(fr):
                ax.axhline(fr["mean"].iloc[0], color=c, ls=":", lw=1.2)
        ax.set_xscale("log")
        ax.set_xlabel("Backbone learning rate in fine-tuning (log scale; head lr fixed)")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title("Fine-tuning with a too-large backbone lr (dotted: frozen backbone)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig2_backbone_lr.png"), dpi=200)
        plt.close(fig)

    # ---- extra: other backbone
    eb = df[df.stage == "extra_backbone"]
    if len(eb) and len(main_df):
        ref = main_df[main_df.budget.isin(eb.budget.unique()) & main_df.seed.isin(eb.seed.unique())]
        both = pd.concat([ref, eb])
        s3 = summarize(both, ["arch", "method", "budget"])
        s3.to_csv("results/summary_backbone.csv", index=False)
        md.append(f"## Extra: backbone ablation, test % (same {eb.seed.nunique()} seeds for both)\n")
        md.append("| Labels / class | " + " | ".join(f"{a} {m}" for a in ("resnet18", "mobilenet_v2") for m in ORDER) + " |")
        md.append("|---|" + "---|" * 6)
        for b in sorted(s3.budget.unique()):
            cells = []
            for a in ("resnet18", "mobilenet_v2"):
                for m in ORDER:
                    r = s3[(s3.arch == a) & (s3.method == m) & (s3.budget == b)]
                    cells.append(fmt(r["mean"].iloc[0], r["std"].iloc[0]) if len(r) else "–")
            md.append(f"| {b} | " + " | ".join(cells) + " |")
        md.append("")
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for a, ls, mk in (("resnet18", "-", "o"), ("mobilenet_v2", "--", "^")):
            for m in ORDER:
                r = s3[(s3.arch == a) & (s3.method == m)].sort_values("budget")
                ax.plot(r.budget, r["mean"], ls=ls, marker=mk, color=COLORS[m], lw=1.8,
                        label=f"{'ResNet-18' if a == 'resnet18' else 'MobileNetV2'} – {m}")
        ax.set_xscale("log")
        bb = sorted(s3.budget.unique())
        ax.set_xticks(bb)
        ax.set_xticklabels([str(x) for x in bb])
        ax.set_xlabel("Labelled training examples per class (log scale)")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title("Backbone ablation: ResNet-18 (solid) vs MobileNetV2 (dashed)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7.5, ncol=2, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig3_backbone_ablation.png"), dpi=200)
        plt.close(fig)

    with open("results/tables.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote results/tables.md and figures in {FIG}/")


if __name__ == "__main__":
    main()
