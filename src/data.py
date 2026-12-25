"""EuroSAT: the fixed split, the label budgets, and the GPU input pipeline.

Split (fixed once, independent of the run seed, so that every method and every
seed is evaluated on exactly the same images):

    per class:  20 %                 -> TEST   (used once per run, final number)
                100 images           -> VALIDATION (model selection, tuning)
                everything else      -> TRAINING POOL (~1 500-2 300 per class)

EuroSAT has no official test split, so we make one with a fixed seed.

A label budget of k examples per class draws k images of every class from
the training pool with the RUN seed.  The subsets are nested: for one seed,
the 10 images of budget 10 are among the 50 of budget 50, and so on, so the
budgets differ only in the number of labels.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_cache(path):
    z = np.load(path)
    return z["images"], z["labels"], [str(c) for c in z["classes"]]


def fixed_split(labels, split_seed=0, test_fraction=0.2, val_per_class=100):
    """Return index arrays (pool, val, test), stratified by class."""
    rng = np.random.default_rng(split_seed)
    pool, val, test = [], [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        idx = idx[rng.permutation(len(idx))]
        n_test = int(round(test_fraction * len(idx)))
        test.append(idx[:n_test])
        val.append(idx[n_test:n_test + val_per_class])
        pool.append(idx[n_test + val_per_class:])
    pool, val, test = (np.concatenate(a) for a in (pool, val, test))
    assert not (set(pool) & set(val) or set(pool) & set(test) or set(val) & set(test))
    return pool, val, test


def label_budget(labels, pool, per_class, seed):
    """k = per_class labelled examples of every class, drawn from the pool with `seed`.

    The permutation of each class depends only on (seed, class), so the
    subsets for budgets 10 < 25 < 50 ... are nested for a fixed seed.
    """
    chosen = []
    for c in np.unique(labels[pool]):
        idx = pool[labels[pool] == c]
        rng = np.random.default_rng([seed, int(c)])
        idx = idx[rng.permutation(len(idx))]
        if per_class > len(idx):
            raise ValueError(f"class {c} has only {len(idx)} pool images < {per_class}")
        chosen.append(idx[:per_class])
    return np.concatenate(chosen)


class GPUImages:
    """Holds uint8 images on the GPU and produces normalized, resized batches.

    Images are tiny (64 x 64), so keeping them on the GPU and augmenting there
    is much faster than a CPU DataLoader (and avoids Windows worker issues).
    """

    def __init__(self, images_uint8, labels, device, img_size):
        x = torch.from_numpy(images_uint8).permute(0, 3, 1, 2).contiguous()   # N, 3, 64, 64
        self.x = x.to(device)
        self.y = torch.from_numpy(labels).to(device)
        self.device = device
        self.img_size = img_size
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def _normalize(self, x):
        # ImageNet statistics: the pretrained backbone expects inputs standardized
        # with the statistics of its SOURCE data.  The scratch model gets the same
        # input, so the three methods differ only in initialization and training.
        return (x - self.mean) / self.std

    def eval_batch(self, idx):
        """Deterministic: upsample 64 -> img_size (bilinear) and normalize."""
        x = self.x[idx].float().div_(255.0)
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear",
                          align_corners=False, antialias=False)
        return self._normalize(x), self.y[idx]

    def train_batch(self, idx, gen):
        """Random augmentation, label preserving for satellite images:
        rotation by a multiple of 90 degrees, horizontal / vertical flip, and a
        random crop of 80-100 % of the side (a "random resized crop"), all done
        in ONE affine resampling that also upsamples to img_size."""
        x = self.x[idx].float().div_(255.0)
        n = x.shape[0]
        k = torch.randint(0, 4, (n,), device=self.device, generator=gen).float()   # rot90 count
        ang = k * (math.pi / 2)
        cos, sin = torch.cos(ang).round(), torch.sin(ang).round()
        flip = torch.where(torch.rand(n, device=self.device, generator=gen) < 0.5, -1.0, 1.0)
        s = 0.8 + 0.2 * torch.rand(n, device=self.device, generator=gen)          # crop side fraction
        tx = (torch.rand(n, device=self.device, generator=gen) * 2 - 1) * (1 - s)
        ty = (torch.rand(n, device=self.device, generator=gen) * 2 - 1) * (1 - s)
        theta = torch.zeros(n, 2, 3, device=self.device)
        theta[:, 0, 0] = s * cos * flip
        theta[:, 0, 1] = -s * sin
        theta[:, 1, 0] = s * sin * flip
        theta[:, 1, 1] = s * cos
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, (n, 3, self.img_size, self.img_size), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        return self._normalize(x), self.y[idx]
