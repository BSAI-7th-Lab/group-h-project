"""Module 14 - Feature selection with Binary PSO + SVM defect classifier.

Data:      Magnetic Tile Defect dataset (scripts/download_mtd.py), 6 classes:
           Blowhole, Break, Crack, Fray, Free (no defect), Uneven.
Features:  51 hand-crafted features per image: intensity stats, GLCM texture,
           LBP histogram, edge/gradient, Gabor energy, Hu shape moments.
Swarm:     Binary PSO picks a feature subset. Fitness (Emary et al. 2016):
           F = 0.99 * 5-fold CV accuracy(SVM on chosen features) + 0.01 * (1 - k / 51)
           5 particles start from the ANOVA top-5/10/15/20/25 subsets (filter + wrapper
           hybrid), the rest start random with P(bit) = 0.3. Use --no-seed for pure BPSO.
Baselines: SVM on all 51 features; ANOVA SelectKBest with the same k.
Protocol:  stratified 70/30 split. BPSO only sees the training part (5-fold CV inside it);
           the 30% test part is used once at the end.

Run from backend/:
    python -m modules.classifier                 # one run, seed 0
    python -m modules.classifier --runs 30       # 30 seeds -> experiments/results/classifier.csv
"""
import argparse
import os
import time

import cv2
import numpy as np
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.binary_pso import run as binary_pso

SIZE = 128
DATA_DIR = "data/mtd"
LIST_FILE = "data/mtd_list.csv"
CACHE = "data/mtd_features.npz"
ALPHA = 0.99  # weight of accuracy vs. fewer features


# ---------- features ----------

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def feature_names():
    names = ["mean", "std", "skew", "kurtosis", "entropy", "p10", "p90"]
    names += [f"glcm_{p}_d{d}" for d in (1, 3) for p in GLCM_PROPS]
    names += [f"lbp_{i}" for i in range(10)]
    names += ["edge_density", "grad_mean", "grad_std", "lap_var"]
    names += [f"gabor_{o}_{f}" for o in (0, 45, 90, 135) for f in ("lo", "hi")]
    names += [f"hu_{i}" for i in range(7)]
    names += ["dark_ratio", "bright_ratio", "blob_count"]
    return names


def _gabor_kernels():
    ks = []
    for theta in (0, 45, 90, 135):
        for lam in (4.0, 10.0):
            ks.append(cv2.getGaborKernel((15, 15), 3.0, np.deg2rad(theta), lam, 0.5, 0))
    return ks


_GABOR = _gabor_kernels()


def extract_features(image):
    """51-value feature vector for one image (any size, gray or colour)."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    f = img.astype(np.float64)

    # intensity statistics
    hist = np.bincount(img.ravel(), minlength=256) / img.size
    nz = hist[hist > 0]
    feats = [f.mean(), f.std(), skew(f.ravel()), kurtosis(f.ravel()), -np.sum(nz * np.log2(nz)),
             np.percentile(f, 10), np.percentile(f, 90)]

    # GLCM texture (32 grey levels, 4 directions averaged)
    q = (img // 8).astype(np.uint8)
    for d in (1, 3):
        g = graycomatrix(q, [d], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32,
                         symmetric=True, normed=True)
        feats += [graycoprops(g, p).mean() for p in GLCM_PROPS]

    # LBP uniform histogram (P=8, R=1 -> 10 bins)
    lbp = local_binary_pattern(img, 8, 1, method="uniform")
    feats += list(np.bincount(lbp.astype(int).ravel(), minlength=10)[:10] / lbp.size)

    # edges and gradients
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    med = float(np.median(blur))
    edges = cv2.Canny(blur, int(0.66 * med), int(min(255, 1.33 * med + 1)))
    gx, gy = cv2.Sobel(f, cv2.CV_64F, 1, 0), cv2.Sobel(f, cv2.CV_64F, 0, 1)
    mag = np.hypot(gx, gy)
    feats += [edges.mean() / 255, mag.mean(), mag.std(), cv2.Laplacian(f, cv2.CV_64F).var()]

    # Gabor energy
    for k in _GABOR:
        feats.append(np.abs(cv2.filter2D(f, cv2.CV_64F, k)).mean())

    # shape: Hu moments of the darkest regions (defects are usually darker)
    _, dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hu = cv2.HuMoments(cv2.moments(dark, binaryImage=True)).ravel()
    feats += list(-np.sign(hu) * np.log10(np.abs(hu) + 1e-30))

    # small dark / bright spot statistics
    m, s = f.mean(), f.std() + 1e-6
    dark_spots = (f < m - 2 * s).astype(np.uint8)
    n_blobs = cv2.connectedComponents(dark_spots)[0] - 1
    feats += [(f < m - 2 * s).mean(), (f > m + 2 * s).mean(), n_blobs]

    out = np.nan_to_num(np.array(feats, dtype=np.float64))
    assert out.size == len(feature_names())
    return out


def load_dataset(use_cache=True):
    """Features X (n, 51), labels y (n,), class names, file paths."""
    if use_cache and os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return z["X"], z["y"], [str(c) for c in z["classes"]], [str(q) for q in z["paths"]]
    import csv
    with open(LIST_FILE) as fh:
        rows = list(csv.DictReader(fh))
    classes = sorted({r["label"] for r in rows})
    X, y, paths = [], [], []
    for r in rows:
        img = cv2.imread(os.path.join(DATA_DIR, r["path"]), cv2.IMREAD_GRAYSCALE)
        X.append(extract_features(img))
        y.append(classes.index(r["label"]))
        paths.append(r["path"])
    X, y = np.array(X), np.array(y)
    np.savez(CACHE, X=X, y=y, classes=np.array(classes), paths=np.array(paths))
    return X, y, classes, paths


# ---------- model helpers ----------

def make_svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=100, gamma="scale"))


def evaluate(X_tr, y_tr, X_te, y_te, cols):
    t = time.time()
    model = make_svm().fit(X_tr[:, cols], y_tr)
    pred = model.predict(X_te[:, cols])
    return {"accuracy": accuracy_score(y_te, pred), "macro_f1": f1_score(y_te, pred, average="macro"),
            "n_features": len(cols), "train_time": time.time() - t}


class FeatureSelectionProblem:
    """dim bits; fitness = ALPHA * 5-fold CV accuracy + (1 - ALPHA) * (1 - k / dim)."""

    def __init__(self, X, y, seed=0, folds=5):
        self.X, self.y, self.dim = X, y, X.shape[1]
        self.cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        self.cache = {}

    def fitness(self, bits):
        key = bytes(np.asarray(bits, dtype=np.int8))
        if key not in self.cache:
            cols = np.flatnonzero(bits)
            if len(cols) == 0:
                self.cache[key] = 0.0
            else:
                acc = cross_val_score(make_svm(), self.X[:, cols], self.y, cv=self.cv).mean()
                self.cache[key] = ALPHA * acc + (1 - ALPHA) * (1 - len(cols) / self.dim)
        return self.cache[key]


def split(X, y, seed):
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)


# ---------- swarm and baselines ----------

def anova_masks(X, y, sizes=(5, 10, 15, 20, 25)):
    """Bit masks of the ANOVA top-k features, used as starting particles."""
    order = np.argsort(-np.nan_to_num(f_classif(X, y)[0]))
    masks = []
    for k in sizes:
        m = np.zeros(X.shape[1], dtype=np.int8)
        m[order[:k]] = 1
        masks.append(m)
    return masks


def run_swarm(X, y, seed=0, n_particles=20, iters=30, seeded=True) -> dict:
    X_tr, X_te, y_tr, y_te = split(X, y, seed)
    prob = FeatureSelectionProblem(X_tr, y_tr, seed=seed)
    res = binary_pso(prob, n_particles=n_particles, iters=iters, seed=seed,
                     init_masks=anova_masks(X_tr, y_tr) if seeded else None,
                     init_prob=0.3 if seeded else 0.5)
    cols = res.best_params["selected"]
    names = feature_names()
    return {"selected": cols, "selected_names": [names[i] for i in cols],
            "params": res.best_params, "fitness": res.best_fitness, "history": res.history,
            "runtime": res.runtime, "metrics": evaluate(X_tr, y_tr, X_te, y_te, cols)}


def run_baseline(X, y, seed=0, k=None) -> dict:
    """SVM on all features (main baseline) and ANOVA top-k (k = BPSO's subset size)."""
    X_tr, X_te, y_tr, y_te = split(X, y, seed)
    out = {"all_features": {"metrics": evaluate(X_tr, y_tr, X_te, y_te, np.arange(X.shape[1]))}}
    if k:
        cols = SelectKBest(f_classif, k=k).fit(X_tr, y_tr).get_support(indices=True)
        out["anova_k"] = {"selected": cols.tolist(), "metrics": evaluate(X_tr, y_tr, X_te, y_te, cols)}
    return out


def train_final(X, y, cols):
    """Model on all data with the chosen features (for the API / UI later)."""
    return make_svm().fit(X[:, cols], y)


def predict(image, model, cols, classes):
    return classes[int(model.predict(extract_features(image)[cols][None, :])[0])]


# ---------- command line ----------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Binary PSO feature selection + SVM")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--particles", type=int, default=20)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--no-seed", action="store_true", help="pure BPSO, no ANOVA starting particles")
    a = ap.parse_args()

    X, y, classes, _ = load_dataset()
    print(f"{len(y)} images, {X.shape[1]} features, classes: {classes}")
    rows = []
    for seed in range(a.runs):
        sw = run_swarm(X, y, seed=seed, n_particles=a.particles, iters=a.iters, seeded=not a.no_seed)
        bl = run_baseline(X, y, seed=seed, k=sw["params"]["n_selected"])
        for method, m in [("BPSO+SVM", sw["metrics"]), ("All features+SVM", bl["all_features"]["metrics"]),
                          ("ANOVA-k+SVM", bl["anova_k"]["metrics"])]:
            rows.append({"seed": seed, "method": method, **m,
                         "bpso_runtime": sw["runtime"] if method == "BPSO+SVM" else 0})
        print(f"seed {seed}: BPSO k={sw['params']['n_selected']} acc={sw['metrics']['accuracy']:.3f} | "
              f"all acc={bl['all_features']['metrics']['accuracy']:.3f} | "
              f"anova acc={bl['anova_k']['metrics']['accuracy']:.3f} | {sw['runtime']:.0f}s")
        if seed == 0:
            print("selected:", ", ".join(sw["selected_names"]))
    if a.runs > 1:
        import pandas as pd
        os.makedirs("experiments/results", exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv("experiments/results/classifier.csv", index=False)
        print(df.groupby("method")[["accuracy", "macro_f1", "n_features"]].agg(["mean", "std"]).round(3))
