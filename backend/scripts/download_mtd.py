"""Download the Magnetic Tile Defect (MTD) dataset from GitHub (run from backend/).

    python scripts/download_mtd.py               # up to 100 defect-free + all defect images
    python scripts/download_mtd.py --free 150

Source: https://github.com/abin24/Magnetic-tile-defect-datasets.
6 classes: Blowhole, Break, Crack, Fray, Free (no defect), Uneven. Each image has a
defect mask (.png) with the same name.

Creates (data/ is in .gitignore):
    data/mtd/<Class>/<name>.jpg   data/mtd/<Class>/<name>_mask.png   data/mtd_list.csv
"""
import argparse
import csv
import glob
import os
import random
import shutil
import subprocess
import tempfile

REPO = "https://github.com/abin24/Magnetic-tile-defect-datasets..git"
CLASSES = ["Blowhole", "Break", "Crack", "Fray", "Free", "Uneven"]
OUT = "data/mtd"


def run(cmd, cwd=None):
    print(">", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main(n_free, seed):
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "mtd")
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, repo])
        run(["git", "sparse-checkout", "set"] + [f"MT_{c}" for c in CLASSES], cwd=repo)
        rows = []
        for c in CLASSES:
            imgs = sorted(glob.glob(os.path.join(repo, f"MT_{c}", "Imgs", "*.jpg")))
            if c == "Free":  # 952 defect-free images: take a fixed random sample
                imgs = sorted(random.Random(seed).sample(imgs, min(n_free, len(imgs))))
            os.makedirs(os.path.join(OUT, c), exist_ok=True)
            for p in imgs:
                name = os.path.splitext(os.path.basename(p))[0]
                shutil.copy(p, os.path.join(OUT, c, name + ".jpg"))
                mask = p[:-4] + ".png"
                if os.path.exists(mask):
                    shutil.copy(mask, os.path.join(OUT, c, name + "_mask.png"))
                rows.append([f"{c}/{name}.jpg", c])
            print(f"{c:9s} {len(imgs)} images")
    with open("data/mtd_list.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)
    print(f"MTD: {len(rows)} images -> {OUT}/, list in data/mtd_list.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--free", type=int, default=100, help="defect-free images to keep")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.free, a.seed)
