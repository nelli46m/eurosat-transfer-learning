"""Download EuroSAT (RGB) and cache it as one compact .npz file.

    python download_data.py            # ~90 MB download, ~330 MB cache

EuroSAT RGB: 27 000 Sentinel-2 satellite patches, 64 x 64 pixels, 10 land-use
classes (Helber et al., 2019).  The download itself uses torchvision's
`datasets.EuroSAT` (it fetches the official zip from the torchgeo mirror on
Hugging Face); if that fails we try the original DFKI URL.

The dataset is NOT committed to the repository: this script recreates it.
"""

import argparse
import os
import sys
import urllib.request
import zipfile

import numpy as np
from PIL import Image

FALLBACK_URL = "https://madm.dfki.de/files/sentinel/EuroSAT.zip"


def _download_with_torchvision(root):
    from torchvision import datasets
    datasets.EuroSAT(root=root, download=True)          # extracts to root/eurosat/2750


def _download_fallback(root):
    target = os.path.join(root, "eurosat")
    os.makedirs(target, exist_ok=True)
    zpath = os.path.join(target, "EuroSAT.zip")
    print(f"  downloading {FALLBACK_URL} ...")
    urllib.request.urlretrieve(FALLBACK_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(target)
    os.remove(zpath)


def find_image_dir(root):
    """The folder that contains one sub-folder per class (named 2750 in the zip)."""
    for dirpath, dirnames, _ in os.walk(root):
        if "AnnualCrop" in dirnames and "SeaLake" in dirnames:
            return dirpath
    return None


def build_cache(root):
    """Read every JPEG once and store (images uint8 N x 64 x 64 x 3, labels, class names).

    Files are sorted (class folder alphabetical, then file name) so the cache,
    and therefore the train / val / test split, is identical on every machine.
    """
    img_dir = find_image_dir(root)
    if img_dir is None:
        raise RuntimeError(f"no EuroSAT class folders found under {root}")
    classes = sorted(d for d in os.listdir(img_dir) if os.path.isdir(os.path.join(img_dir, d)))
    images, labels, names = [], [], []
    for c, cls in enumerate(classes):
        files = sorted(f for f in os.listdir(os.path.join(img_dir, cls)) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif")))
        for f in files:
            img = Image.open(os.path.join(img_dir, cls, f)).convert("RGB")
            if img.size != (64, 64):
                img = img.resize((64, 64), Image.BILINEAR)
            images.append(np.asarray(img, dtype=np.uint8))
            labels.append(c)
            names.append(f"{cls}/{f}")
        print(f"  {cls:<22s} {len(files):5d} images")
    images = np.stack(images)
    labels = np.asarray(labels, dtype=np.int64)
    out = os.path.join(root, "eurosat_rgb64.npz")
    np.savez(out, images=images, labels=labels, classes=np.asarray(classes), names=np.asarray(names))
    print(f"  cached {len(labels)} images -> {out}")
    return out


def ensure_data(root="data"):
    cache = os.path.join(root, "eurosat_rgb64.npz")
    if os.path.exists(cache):
        return cache
    os.makedirs(root, exist_ok=True)
    if find_image_dir(root) is None:
        try:
            _download_with_torchvision(root)
        except Exception as exc:                         # mirror down, old torchvision, ...
            print(f"  torchvision download failed ({exc}); trying {FALLBACK_URL}")
            _download_fallback(root)
    return build_cache(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    args = p.parse_args()
    ensure_data(args.root)
    sys.exit(0)
