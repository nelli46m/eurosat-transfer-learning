"""One training run:  a method, a label budget, a seed  ->  one row of a CSV.

    python train.py --method finetune --budget 50 --seed 0 --lr 3e-3 --lr-backbone 1e-4
    python train.py --method scratch  --budget 10 --seed 1 --lr 1e-3
    python train.py --method frozen   --budget 100 --seed 2 --lr 1e-2 --arch mobilenet_v2

Training budget: a fixed number of gradient steps per label budget (from
configs/experiments.json), identical for the three methods.  The validation
accuracy is measured at `eval_points` evenly spaced steps; the weights with the
best validation accuracy are kept (early stopping by model selection), and the
TEST set is evaluated exactly once, with those weights, at the very end.
With --no-test (used for hyper-parameter tuning) the test set is not touched.
"""

import argparse
import copy
import csv
import json
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

from download_data import ensure_data
from src.data import GPUImages, fixed_split, label_budget, load_cache
from src.models import build_model, count_params, param_groups, prepare, set_train_mode

CSV_FIELDS = ["stage", "arch", "method", "budget", "seed", "lr", "lr_backbone", "steps",
              "img_size", "n_train", "trainable_params", "best_val_acc", "best_step",
              "final_val_acc", "test_acc", "train_acc_last", "minutes", "timestamp"]

_DATA_CACHE = {}


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_config(path="configs/experiments.json"):
    with open(path) as f:
        return json.load(f)


def get_data(cfg, device):
    """Load the cache and the fixed split once per process."""
    key = (cfg["data"]["root"], cfg["train"]["img_size"], str(device))
    if key not in _DATA_CACHE:
        images, labels, classes = load_cache(ensure_data(cfg["data"]["root"]))
        pool, val, test = fixed_split(labels, cfg["data"]["split_seed"],
                                      cfg["data"]["test_fraction"], cfg["data"]["val_per_class"])
        store = GPUImages(images, labels, device, cfg["train"]["img_size"])
        _DATA_CACHE[key] = dict(store=store, labels=labels, classes=classes,
                                pool=pool, val=val, test=test)
    return _DATA_CACHE[key]


@torch.no_grad()
def evaluate(model, store, idx, device, bs=500):
    """Accuracy over the WHOLE index set (dropout off, batch norm on running stats)."""
    model.eval()
    correct = 0
    for i in range(0, len(idx), bs):
        b = torch.as_tensor(idx[i:i + bs], device=device)
        x, y = store.eval_batch(b)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x.contiguous(memory_format=torch.channels_last))
        correct += (logits.argmax(1) == y).sum().item()
    return correct / len(idx)


def lr_lambda(total_steps, warmup_fraction):
    """Linear warm-up, then cosine decay to 0.  Multiplies every group's own lr,
    so the backbone / head ratio of fine-tuning is preserved."""
    warm = max(1, int(round(warmup_fraction * total_steps)))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1.0 + np.cos(np.pi * t))
    return f


def run(cfg, method, budget, seed, lr, lr_backbone=None, arch="resnet18", stage="manual",
        do_test=True, verbose=True, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tc = cfg["train"]
    steps = int(tc["steps_by_budget"][str(budget)])
    d = get_data(cfg, device)
    store, labels = d["store"], d["labels"]

    set_seed(seed)
    train_idx = label_budget(labels, d["pool"], budget, seed)
    model, head = build_model(arch, pretrained=(method != "scratch"), n_classes=len(d["classes"]))
    prepare(model, head, method)
    model = model.to(device).to(memory_format=torch.channels_last)
    groups = param_groups(model, head, method, lr, lr_backbone)
    optimizer = torch.optim.AdamW(groups, weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(steps, tc["warmup_fraction"]))
    loss_fn = nn.CrossEntropyLoss()
    trainable, _ = count_params(model)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n, bs = len(train_idx), tc["batch_size"]
    train_idx_t = torch.as_tensor(train_idx, device=device)
    eval_at = set(np.unique(np.linspace(steps / tc["eval_points"], steps, tc["eval_points"]).round().astype(int)))

    best_acc, best_step, best_state = -1.0, 0, None
    perm, pos = None, n
    run_correct, run_seen = 0, 0
    t0 = time.time()
    set_train_mode(model, method)
    for step in range(1, steps + 1):
        # mini-batch gradient descent: reshuffle the training set every epoch
        if pos + bs > n:
            perm = train_idx_t[torch.randperm(n, device=device, generator=gen)]
            pos = 0
        b = perm[pos:pos + min(bs, n)]
        pos += min(bs, n)
        x, y = store.train_batch(b, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x.contiguous(memory_format=torch.channels_last))
            loss = loss_fn(logits.float(), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        run_correct += (logits.argmax(1) == y).sum().item()
        run_seen += len(y)

        if step in eval_at:
            va = evaluate(model, store, d["val"], device)
            if va > best_acc:
                best_acc, best_step = va, step
                best_state = copy.deepcopy(model.state_dict())
            if verbose:
                print(f"    step {step:5d}/{steps}  loss {loss.item():.3f}  train acc {run_correct / run_seen:.3f}"
                      f"  val acc {va:.4f}{' *' if step == best_step else ''}")
            train_acc_last = run_correct / run_seen
            run_correct, run_seen = 0, 0
            set_train_mode(model, method)
    final_val = va

    model.load_state_dict(best_state)                     # weights chosen on VALIDATION
    test_acc = evaluate(model, store, d["test"], device) if do_test else float("nan")
    minutes = (time.time() - t0) / 60
    row = dict(stage=stage, arch=arch, method=method, budget=budget, seed=seed, lr=lr,
               lr_backbone=lr_backbone if lr_backbone is not None else "",
               steps=steps, img_size=tc["img_size"], n_train=n, trainable_params=trainable,
               best_val_acc=round(best_acc, 5), best_step=best_step, final_val_acc=round(final_val, 5),
               test_acc=round(test_acc, 5) if do_test else "", train_acc_last=round(train_acc_last, 5),
               minutes=round(minutes, 3), timestamp=datetime.now().isoformat(timespec="seconds"))
    if verbose:
        print(f"  -> best val {best_acc:.4f} @ step {best_step}"
              + (f" | TEST {test_acc:.4f}" if do_test else " | (test not used)") + f" | {minutes:.1f} min")
    return row


def append_row(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=["scratch", "frozen", "finetune"])
    p.add_argument("--budget", type=int, required=True, help="labelled examples per class")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, required=True, help="lr of the head (scratch: of everything)")
    p.add_argument("--lr-backbone", type=float, default=None, help="finetune only")
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "mobilenet_v2"])
    p.add_argument("--config", default="configs/experiments.json")
    p.add_argument("--no-test", action="store_true", help="do not touch the test set (tuning)")
    p.add_argument("--csv", default="results/manual_runs.csv")
    a = p.parse_args()
    cfg = load_config(a.config)
    row = run(cfg, a.method, a.budget, a.seed, a.lr, a.lr_backbone, a.arch, stage="manual",
              do_test=not a.no_test)
    append_row(a.csv, row)
    print(f"  row appended to {a.csv}")


if __name__ == "__main__":
    main()
