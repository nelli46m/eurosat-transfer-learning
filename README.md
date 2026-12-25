# Transfer learning versus training from scratch on small data — EuroSAT RGB

**Deep Learning — Independent Work, Topic 2.**  Author: Nelli M.

## Question

> At how many labelled examples per class does an ImageNet-pretrained backbone
> stop being necessary, and when does full fine-tuning overtake a frozen
> backbone?

We answer it on **EuroSAT RGB** (Sentinel-2 satellite images, 10 land-use
classes, 64 × 64 px; not an ImageNet-like domain) with a **ResNet-18**, for
label budgets of **10, 25, 50, 100, 250 and 500 examples per class**, comparing
three models with the same architecture and the same number of gradient steps:

| Method | Initialization | What is trained | Learning rate(s) |
|---|---|---|---|
| `scratch`  | random | everything | one lr |
| `frozen`   | ImageNet | only the new head (backbone `requires_grad=False`, BatchNorm in eval mode) | one lr (head) |
| `finetune` | ImageNet | everything | **two** lrs: small for the backbone, larger for the head |

The report is [`report/report.pdf`](report/report.pdf); all numbers are in
[`results/results.csv`](results/results.csv) (one row per run, 82 runs).

## Answer (test accuracy %, mean ± std over 3 seeds)

| Labels / class | Scratch | Frozen | Fine-tune |
|---|---|---|---|
| 10  | 60.5 ± 0.7 | 79.0 ± 1.1 | **82.0 ± 0.2** |
| 25  | 70.4 ± 0.8 | 83.3 ± 0.6 | **87.0 ± 0.9** |
| 50  | 75.5 ± 0.1 | 86.2 ± 0.6 | **90.8 ± 1.2** |
| 100 | 80.3 ± 1.7 | 87.6 ± 0.9 | **92.8 ± 0.8** |
| 250 | 82.9 ± 1.2 | 89.3 ± 0.2 | **94.5 ± 0.4** |
| 500 | 85.5 ± 0.1 | 89.9 ± 0.3 | **95.6 ± 0.2** |

The pretrained backbone is necessary at every budget from 10 to 500 labels per class. Fine-tuning beats
scratch by 21.4 pp at 10 and by 10.1 pp at 500. A log-linear extrapolation puts the point where scratch catches up at about
1 400 labels per class for the frozen backbone and about 15 000 for fine-tuning. Fine-tuning overtakes the frozen backbone
already at 10 labels per class, and its advantage grows with more labels (+2.9 → +5.7 pp). A backbone learning rate as large
as the head's (1e-2) makes fine-tuning worse than the frozen backbone at 10 and 50 labels per class.

## How to run

```bash
pip install -r requirements.txt          # PyTorch (CPU or CUDA build) + numpy, pandas, matplotlib, pillow
python download_data.py                  # EuroSAT RGB (~90 MB) -> data/eurosat_rgb64.npz (not committed)
python run_all.py                        # EVERYTHING: tuning, main experiment, extras, tables, figures, report PDF
```

`run_all.py` reads the fixed configuration [`configs/experiments.json`](configs/experiments.json)
and is resumable (a run already in `results/results.csv` is skipped; delete the
CSV to recompute everything).  Single stages:

```bash
python run_all.py --stage tune            # learning rates chosen on the VALIDATION set
python run_all.py --stage main            # 3 methods x 6 budgets x 3 seeds
python run_all.py --stage extra_lr        # fine-tuning with a too-large backbone lr
python run_all.py --stage extra_backbone  # ablation: MobileNetV2 instead of ResNet-18
python run_all.py --stage analyze         # tables (results/tables.md) and figures (figures/)
python run_all.py --stage report          # report/report.pdf, every number filled in from results/results.csv
```

One run by hand (method and seed on the command line):

```bash
python train.py --method finetune --budget 50 --seed 0 --lr 1e-3 --lr-backbone 1e-4
python train.py --method scratch  --budget 10 --seed 1 --lr 1e-3
python train.py --method frozen   --budget 100 --seed 2 --lr 1e-2 --arch mobilenet_v2
python train.py --method frozen   --budget 50 --seed 0 --lr 1e-2 --no-test     # tuning: test set untouched
```

The reported numbers were produced on a laptop **CPU** (16 threads, PyTorch
2.16, torchvision 0.29) in about 3 hours.  The code uses the GPU automatically if
one is available (bfloat16 autocast), which is much faster; GPU numbers can
differ from the CPU numbers in the last digit because of floating-point
non-determinism.

## Experimental design (requirements 2–5)

* **Same data, same architecture, same budget.**  The three methods use the
  same ResNet-18 with the same new `Linear(512, 10)` head, the same images, the same
  augmentation, the same optimizer (AdamW, weight decay 1e-4, 5 % warm-up then
  cosine decay), batch size 64 and **the same number of gradient steps** for a
  given label budget (300, 300, 400, 500, 750, 1000 steps for 10 … 500 labels
  per class).
* **Split.**  EuroSAT has no official test split, so a fixed stratified split is
  made once with `split_seed = 0` ([`src/data.py`](src/data.py)): 20 % of every
  class is the **test set** (5 400 images), 100 images per class are the
  **validation set** (1 000 images), the remaining 20 600 images are the
  training pool.  A label budget of *k* draws *k* images per class from the pool
  with the run seed (nested subsets: the 10 images of a seed are among its 50).
* **Validation / test separation.**  Learning rates are chosen in the `tune`
  stage on the validation set (budget 50, a separate seed 100, test set never
  evaluated: `do_test=False`).  Inside every run, the checkpoint with the best
  validation accuracy is kept (model selection / early stopping); the **test set
  is evaluated exactly once per run**, with that checkpoint, after training.
* **Seeds.**  Main result: 3 seeds (0, 1, 2), reported as mean ± standard
  deviation.  The seed fixes the label subset, the head initialization, the
  batch order and the augmentation.  The extras use one seed (allowed for
  secondary experiments).
* **Reproducibility.**  Fixed seeds, fixed config file, one command
  (`python run_all.py`).

## Files

```
download_data.py         downloads EuroSAT RGB, caches it as one .npz (dataset not committed)
configs/experiments.json every hyper-parameter, budget, seed and grid of the report
src/data.py              fixed split, label budgets, GPU/CPU input pipeline with augmentation
src/models.py            CORE: new head, freezing, BatchNorm in eval mode, the two learning rates
train.py                 one run (CLI: --method --budget --seed --lr --lr-backbone --arch)
run_all.py               all stages in order, resumable, appends to results/results.csv
analyze.py               summary tables (results/*.csv, results/tables.md) and figures (figures/*.png)
report/template.html     the report text; numbers are [[placeholders]]
report/make_report.py    fills the placeholders from results/results.csv -> report.html -> report.pdf (headless Edge/Chrome)
results_log.txt          console log of the run that produced results/results.csv
results/results.csv      one row per run (stage, method, budget, seed, lrs, val acc, test acc, time)
report/report.pdf        the report (2–4 pages)
```

## What is my own code and what is borrowed (requirement 8)

Written by me: the whole training loop, the split and label-budget sampling,
the augmentation (one affine resampling: rotation by k·90°, flip, random
crop, resize), and the core of the method in [`src/models.py`](src/models.py):
replacing the head (Xavier initialization, zero bias), **freezing** the backbone
(`requires_grad = False`, backbone not given to the optimizer), keeping
**BatchNorm in eval mode** for the frozen backbone, and the **two learning
rates** (two AdamW parameter groups).

Borrowed / adapted (cited):
* Architectures and ImageNet weights: `torchvision.models.resnet18`
  (`ResNet18_Weights.IMAGENET1K_V1`) and `torchvision.models.mobilenet_v2`
  (`MobileNet_V2_Weights.IMAGENET1K_V1`) — https://pytorch.org/vision/stable/models.html
* Dataset download: `torchvision.datasets.EuroSAT` (torchgeo mirror of the
  official zip), https://pytorch.org/vision/stable/generated/torchvision.datasets.EuroSAT.html
* The overall recipe (new head, frozen vs fine-tuned backbone) follows the
  PyTorch transfer-learning tutorial,
  https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html, and
  the course's transfer-learning lab (ants vs bees).
* Dataset: P. Helber, B. Bischke, A. Dengel, D. Borth, *EuroSAT: A Novel Dataset
  and Deep Learning Benchmark for Land Use and Land Cover Classification*,
  IEEE J-STARS, 2019.
