"""Download and prepare the datasets for SwarmVision Inspector (run from backend/).

    python scripts/download_data.py            # BSDS500 subset + standard + noisy images
    python scripts/download_data.py --n 25     # number of BSDS500 test images (default 25)

Creates (data/ is in .gitignore, only bsds_subset.txt is committed):
    data/bsds/images/<id>.jpg    data/bsds/gt/<id>.mat    data/bsds_subset.txt
    data/standard/<name>.png     data/noisy/sigma10|20|30/<name>.png
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

BSDS_REPO = "https://github.com/BIDS/BSDS500.git"
DATA = "data"
STANDARD = ["camera", "astronaut", "coins", "moon", "text", "page", "checkerboard"]
SIGMAS = [10, 20, 30]
NOISE_SEED = 42


def run(cmd, cwd=None):
    print(">", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def download_bsds(n):
    out_img, out_gt = f"{DATA}/bsds/images", f"{DATA}/bsds/gt"
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_gt, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "BSDS500")
        # sparse clone: only the data folder (~70 MB instead of ~390 MB)
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", BSDS_REPO, repo])
        run(["git", "sparse-checkout", "set", "BSDS500/data"], cwd=repo)
        src_img = os.path.join(repo, "BSDS500", "data", "images", "test")
        src_gt = os.path.join(repo, "BSDS500", "data", "groundTruth", "test")
        ids = sorted(f[:-4] for f in os.listdir(src_img) if f.endswith(".jpg"))[:n]
        for i in ids:
            shutil.copy(os.path.join(src_img, i + ".jpg"), out_img)
            shutil.copy(os.path.join(src_gt, i + ".mat"), out_gt)
    with open(f"{DATA}/bsds_subset.txt", "w") as f:
        f.write("\n".join(ids) + "\n")
    print(f"BSDS500: {len(ids)} test images + ground truth -> {DATA}/bsds/")


def make_standard_and_noisy():
    from skimage import data as skdata
    os.makedirs(f"{DATA}/standard", exist_ok=True)
    rng = np.random.default_rng(NOISE_SEED)
    for s in SIGMAS:
        os.makedirs(f"{DATA}/noisy/sigma{s}", exist_ok=True)
    for name in STANDARD:
        img = getattr(skdata, name)()
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.resize(img.astype(np.uint8), (256, 256), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"{DATA}/standard/{name}.png", img)
        for s in SIGMAS:
            noisy = np.clip(img + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(f"{DATA}/noisy/sigma{s}/{name}.png", noisy)
    print(f"Standard: {len(STANDARD)} images -> {DATA}/standard/, noisy sigma {SIGMAS} -> {DATA}/noisy/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--skip-bsds", action="store_true")
    a = ap.parse_args()
    if not a.skip_bsds:
        download_bsds(a.n)
    make_standard_and_noisy()
