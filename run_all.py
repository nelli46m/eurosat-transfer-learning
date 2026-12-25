"""Reproduce every number, table and figure of the report with ONE command:

    python run_all.py                    # download -> tune -> main -> extras -> figures -> report
    python run_all.py --stage tune       # only one stage (tune | main | extra_lr | extra_backbone | analyze | report)

Results go to results/results.csv (one row per run).  The script is resumable:
a run whose row already exists in the CSV is skipped, so an interrupted
session can simply be restarted with the same command.

Stages
  tune            learning rates chosen on the VALIDATION set (budget 50, seed 100;
                  the test set is never evaluated here)
  main            3 methods x 6 label budgets x 3 seeds, ResNet-18, tuned lrs
  extra_lr        fine-tuning with a backbone lr that is too large  (topic's suggested extra)
  extra_backbone  the same comparison with MobileNetV2              (ablation, requirement 12)
  analyze         tables (results/summary_*.csv, results/tables.md) and figures (figures/*.png)
  report          report/report.html and report/report.pdf, numbers filled in from the CSV
"""

import argparse
import csv
import os

from download_data import ensure_data
from train import append_row, load_config, run

CSV_PATH = "results/results.csv"


def _key(stage, arch, method, budget, seed, lr, lr_backbone):
    lb = "" if lr_backbone in (None, "") else f"{float(lr_backbone):.3g}"
    return (stage, arch, method, int(budget), int(seed), f"{float(lr):.3g}", lb)


def done_keys():
    if not os.path.exists(CSV_PATH):
        return set()
    with open(CSV_PATH, newline="") as f:
        return {_key(r["stage"], r["arch"], r["method"], r["budget"], r["seed"], r["lr"], r["lr_backbone"])
                for r in csv.DictReader(f)}


def rows(stage=None):
    if not os.path.exists(CSV_PATH):
        return []
    with open(CSV_PATH, newline="") as f:
        return [r for r in csv.DictReader(f) if stage is None or r["stage"] == stage]


def do_run(cfg, stage, arch, method, budget, seed, lr, lr_backbone=None, do_test=True):
    k = _key(stage, arch, method, budget, seed, lr, lr_backbone)
    if k in done_keys():
        return
    print(f"[{stage}] {arch} {method:8s} budget={budget:<4d} seed={seed} lr={lr:g}"
          + (f" lr_backbone={lr_backbone:g}" if lr_backbone is not None else ""))
    row = run(cfg, method, budget, seed, lr, lr_backbone, arch, stage=stage, do_test=do_test, verbose=False)
    append_row(CSV_PATH, row)
    print(f"   val {row['best_val_acc']:.4f}" + (f"  test {row['test_acc']:.4f}" if do_test else "")
          + f"  ({row['minutes']:.2f} min)")


# ------------------------------------------------------------------ tuning
def stage_tune(cfg):
    t = cfg["tune"]
    b, s = t["budget"], t["seed"]
    for lr in t["scratch_lr"]:
        do_run(cfg, "tune", "resnet18", "scratch", b, s, lr, do_test=False)
    for lr in t["frozen_lr"]:
        do_run(cfg, "tune", "resnet18", "frozen", b, s, lr, do_test=False)
    lr_head = chosen_lrs(cfg)["frozen"]["lr"]          # fine-tuning head lr = best frozen head lr
    for lrb in t["finetune_lr_backbone"]:
        do_run(cfg, "tune", "resnet18", "finetune", b, s, lr_head, lrb, do_test=False)


def chosen_lrs(cfg):
    """The learning rate of each method with the best VALIDATION accuracy in the tuning stage."""
    out = {}
    tune = rows("tune")
    for method in ("scratch", "frozen", "finetune"):
        cand = [r for r in tune if r["method"] == method]
        if not cand:
            continue
        best = max(cand, key=lambda r: float(r["best_val_acc"]))
        out[method] = {"lr": float(best["lr"]),
                       "lr_backbone": float(best["lr_backbone"]) if best["lr_backbone"] else None,
                       "val": float(best["best_val_acc"])}
    return out


# ------------------------------------------------------------------ experiments
def stage_main(cfg):
    lrs = chosen_lrs(cfg)
    m = cfg["main"]
    print("chosen on validation:", lrs)
    for seed in m["seeds"]:
        for budget in m["budgets"]:
            for method in m["methods"]:
                L = lrs[method]
                do_run(cfg, "main", m["arch"], method, budget, seed, L["lr"], L["lr_backbone"])


def stage_extra_lr(cfg):
    lrs = chosen_lrs(cfg)
    e = cfg["extra_lr"]
    for seed in e["seeds"]:
        for budget in e["budgets"]:
            for lrb in e["lr_backbone"]:
                do_run(cfg, "extra_lr", "resnet18", "finetune", budget, seed, lrs["finetune"]["lr"], lrb)


def stage_extra_backbone(cfg):
    lrs = chosen_lrs(cfg)                 # same lrs as ResNet-18: no extra tuning (a limitation)
    e = cfg["extra_backbone"]
    for seed in e["seeds"]:
        for budget in e["budgets"]:
            for method in e["methods"]:
                L = lrs[method]
                do_run(cfg, "extra_backbone", e["arch"], method, budget, seed, L["lr"], L["lr_backbone"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="all",
                   choices=["all", "tune", "main", "extra_lr", "extra_backbone", "analyze", "report"])
    p.add_argument("--config", default="configs/experiments.json")
    a = p.parse_args()
    cfg = load_config(a.config)
    if os.name == "nt":       # Windows: keep the machine from idle-sleeping while experiments run
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    ensure_data(cfg["data"]["root"])
    stages = ["tune", "main", "extra_lr", "extra_backbone", "analyze", "report"] if a.stage == "all" else [a.stage]
    for st in stages:
        print("=" * 72 + f"\nstage: {st}\n" + "=" * 72)
        if st == "analyze":
            import analyze
            analyze.main()
        elif st == "report":
            import subprocess
            import sys
            subprocess.run([sys.executable, os.path.join("report", "make_report.py")], check=True)
        else:
            globals()[f"stage_{st}"](cfg)


if __name__ == "__main__":
    main()
