"""Fill report/template.html with the numbers of results/results.csv -> report/report.html,
then print it to report/report.pdf.   (Called by run_all.py after `analyze`.)

    python report/make_report.py

Every number in the report text is a [[placeholder]] computed here from the CSV,
so the report cannot disagree with the results file.
"""

import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from analyze import crossover   # noqa: E402

SHORT = {"scratch": "sc", "frozen": "fr", "finetune": "ft"}
NAMES = {"scratch": "Scratch", "frozen": "Frozen", "finetune": "Fine-tune"}


def pm(m, s):
    return f"{m:.1f}&nbsp;±&nbsp;{s:.1f}" if np.isfinite(s) else f"{m:.1f}"


def main():
    df = pd.read_csv(os.path.join(ROOT, "results", "results.csv"))
    df["acc"] = df["test_acc"] * 100
    V = {}

    # ---------------- tuning
    tune = df[df.stage == "tune"]
    rows = []
    for method in ("scratch", "frozen", "finetune"):
        t = tune[tune.method == method]
        best = t.loc[t.best_val_acc.idxmax()]
        V[f"lr_{SHORT[method]}"] = f"{best.lr:g}"
        if method == "finetune":
            V["lrb_ft"] = f"{best.lr_backbone:g}"
        cells = []
        for _, r in t.iterrows():
            v = f"{r.lr_backbone:g}" if method == "finetune" else f"{r.lr:g}"
            txt = f"{v}: {100 * r.best_val_acc:.1f}"
            cells.append(f"<b>{txt}</b>" if r.name == best.name else txt)
        rows.append(f"<tr><td>{NAMES[method]}</td><td>{'lr backbone (head lr ' + V['lr_fr'] + ')' if method == 'finetune' else 'lr'}</td><td>{'; '.join(cells)}</td></tr>")
    V["tune_rows"] = "\n".join(rows)
    V["tune_budget"] = str(int(tune.budget.iloc[0]))
    V["tune_seed"] = str(int(tune.seed.iloc[0]))

    # ---------------- main
    main_df = df[df.stage == "main"]
    V["n_seeds"] = str(main_df.seed.nunique())
    V["seeds"] = ", ".join(str(s) for s in sorted(main_df.seed.unique()))
    V["n_runs_total"] = str(len(df))
    budgets = sorted(main_df.budget.unique())
    g = main_df.groupby(["method", "budget"])["acc"].agg(["mean", "std"])
    for method in ("scratch", "frozen", "finetune"):
        for b in budgets:
            V[f"{SHORT[method]}_{b}"] = f"{g.loc[(method, b), 'mean']:.1f}"
            V[f"{SHORT[method]}_{b}_pm"] = pm(g.loc[(method, b), "mean"], g.loc[(method, b), "std"])
    piv = main_df.pivot_table(index=["budget", "seed"], columns="method", values="acc")
    diff = pd.DataFrame({"ft_minus_frozen": piv["finetune"] - piv["frozen"],
                         "ft_minus_scratch": piv["finetune"] - piv["scratch"],
                         "frozen_minus_scratch": piv["frozen"] - piv["scratch"]}).dropna()
    dg = diff.groupby("budget").agg(["mean", "std"])
    trs = []
    for b in budgets:
        best = max(("scratch", "frozen", "finetune"), key=lambda m: g.loc[(m, b), "mean"])
        cells = []
        for m in ("scratch", "frozen", "finetune"):
            c = V[f"{SHORT[m]}_{b}_pm"]
            cells.append(f"<td><b>{c}</b></td>" if m == best else f"<td>{c}</td>")
        d1 = pm(dg.loc[b, ("ft_minus_scratch", "mean")], dg.loc[b, ("ft_minus_scratch", "std")])
        d2 = pm(dg.loc[b, ("ft_minus_frozen", "mean")], dg.loc[b, ("ft_minus_frozen", "std")])
        trs.append(f"<tr><td>{b}</td><td>{10 * b}</td>{''.join(cells)}<td>+{d1}</td><td>+{d2}</td></tr>")
        V[f"gap_fs_{b}"] = f"{dg.loc[b, ('ft_minus_scratch', 'mean')]:.1f}"
        V[f"gap_ff_{b}"] = f"{dg.loc[b, ('ft_minus_frozen', 'mean')]:.1f}"
        V[f"gap_rs_{b}"] = f"{dg.loc[b, ('frozen_minus_scratch', 'mean')]:.1f}"
    V["main_rows"] = "\n".join(trs)
    V["min_ff"] = f"{dg[('ft_minus_frozen', 'mean')].min():.1f}"
    V["n_ff_pos"] = str(int((diff["ft_minus_frozen"] > 0).sum()))
    V["n_pairs"] = str(len(diff))
    for col, key in (("ft_minus_scratch", "fs"), ("frozen_minus_scratch", "rs"), ("ft_minus_frozen", "ff")):
        a, slope, k = crossover(diff, col)
        V[f"fit_a_{key}"] = f"{a:.1f}"
        V[f"fit_b_{key}"] = f"{slope:+.1f}"
        if np.isfinite(k):
            k2 = float(f"{k:.2g}")                       # 2 significant figures: it is an extrapolation
            V[f"k_{key}"] = f"{k2:,.0f}".replace(",", "&#8239;")
        else:
            V[f"k_{key}"] = "∞"
    # smallest budget at which scratch reaches the frozen model's accuracy at the smallest budget
    target = g.loc[("frozen", budgets[0]), "mean"]
    reach = [b for b in budgets if g.loc[("scratch", b), "mean"] >= target]
    V["sc_match_fr10"] = str(reach[0]) if reach else f"more than {budgets[-1]}"
    tr = main_df.groupby(["method", "budget"])["train_acc_last"].mean() * 100
    bs_ = main_df.groupby(["method", "budget"])["best_step"].mean()
    st_ = main_df.groupby("budget")["steps"].first()
    for b in budgets:
        V[f"tr_sc_{b}"] = f"{tr.loc[('scratch', b)]:.0f}"
        V[f"bestfrac_sc_{b}"] = f"{100 * bs_.loc[('scratch', b)] / st_.loc[b]:.0f}"
    tm = main_df.groupby("method")["minutes"].mean()
    for m in ("scratch", "frozen", "finetune"):
        V[f"min_{SHORT[m]}"] = f"{tm[m]:.1f}"
    V["steps_list"] = ", ".join(str(int(main_df[main_df.budget == b].steps.iloc[0])) for b in budgets)
    V["epochs_500"] = f"{main_df[main_df.budget == max(budgets)].steps.iloc[0] * 64 / (10 * max(budgets)):.1f}"
    V["epochs_10"] = f"{main_df[main_df.budget == min(budgets)].steps.iloc[0] * 64 / (10 * min(budgets)):.0f}"

    # ---------------- extra: backbone lr
    ex = df[df.stage == "extra_lr"]
    if len(ex):
        base = main_df[(main_df.method == "finetune") & main_df.budget.isin(ex.budget.unique())
                       & main_df.seed.isin(ex.seed.unique())]
        allft = pd.concat([base, ex])
        e = allft.groupby(["budget", "lr_backbone"])["acc"].mean()
        fro = main_df[(main_df.method == "frozen") & main_df.seed.isin(ex.seed.unique())].groupby("budget")["acc"].mean()
        lrs = sorted(allft.lr_backbone.unique())
        V["exlr_head"] = "".join(f"<th>{l:g}</th>" for l in lrs)
        rr = []
        for b in sorted(ex.budget.unique()):
            cells = "".join(f"<td>{e.loc[(b, l)]:.1f}</td>" for l in lrs)
            rr.append(f"<tr><td>{b}</td>{cells}<td>{fro.loc[b]:.1f}</td></tr>")
            for l in lrs:
                V[f"exlr_{b}_{l:g}"] = f"{e.loc[(b, l)]:.1f}"
            V[f"exfr_{b}"] = f"{fro.loc[b]:.1f}"
        V["exlr_rows"] = "\n".join(rr)
        V["exlr_seeds"] = str(ex.seed.nunique())

    # ---------------- extra: backbone
    eb = df[df.stage == "extra_backbone"]
    if len(eb):
        ref = main_df[main_df.budget.isin(eb.budget.unique()) & main_df.seed.isin(eb.seed.unique())]
        both = pd.concat([ref, eb]).groupby(["arch", "method", "budget"])["acc"].mean()
        rr = []
        for b in sorted(eb.budget.unique()):
            cells = "".join(f"<td>{both.loc[(a, m, b)]:.1f}</td>" for a in ("resnet18", "mobilenet_v2")
                            for m in ("scratch", "frozen", "finetune"))
            rr.append(f"<tr><td>{b}</td>{cells}</tr>")
            for a, ak in (("resnet18", "r"), ("mobilenet_v2", "m")):
                for m in ("scratch", "frozen", "finetune"):
                    V[f"bb_{ak}_{SHORT[m]}_{b}"] = f"{both.loc[(a, m, b)]:.1f}"
        V["bb_rows"] = "\n".join(rr)
        V["bb_seeds"] = str(eb.seed.nunique())

    # ---------------- fill the template
    with open(os.path.join(HERE, os.environ.get("TEMPLATE", "template.html")), encoding="utf-8") as f:
        html = f.read()
    missing = sorted(set(re.findall(r"\[\[([\w.\-]+)\]\]", html)) - set(V))
    if missing:
        raise KeyError(f"placeholders without a value: {missing}")
    html = re.sub(r"\[\[([\w.\-]+)\]\]", lambda m: V[m.group(1)], html)
    out = os.path.join(HERE, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {out}")
    subprocess.run([sys.executable, os.path.join(HERE, "build_pdf.py")], check=True)


if __name__ == "__main__":
    main()
