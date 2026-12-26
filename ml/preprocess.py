"""
preprocess.py  --  Day 1: Data & Preprocessing for Fashion-MNIST (Topic B)
=========================================================================

Run this ONCE (the output is already committed to the shared zip, so teammates
normally do NOT need to run it again).  It:

  1. Downloads the raw Fashion-MNIST files (and verifies their checksums).
  2. Splits the data ONE time into train / validation / test (stratified).
  3. Fits the preprocessing parameters on the TRAINING set only
     (pixel mean/std for the CNN, StandardScaler for the traditional ML model).
  4. Runs integrity checks (no overlap, stratified, official test set intact).
  5. Writes EDA figures and a summary the report can reuse.

Split design (follows the course project rules, section 4.2):
  * Fashion-MNIST ships with an OFFICIAL split: 60,000 train / 10,000 test.
    The brief says to use official partitions when appropriate, so:
        - the official 10,000 test images are the TEST set (untouched),
        - the official 60,000 train images are split ONCE, stratified,
          into 50,000 train + 10,000 validation (1,000 val images per class).
  * Result: 50,000 / 10,000 / 10,000.
  * Both models MUST load this split through data_utils.py.  Nobody re-splits.

Usage:
    python preprocess.py                # full pipeline
    python preprocess.py --seed 42      # (42 is the default; do not change it)
"""

import argparse
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"

SEED = 42
VAL_SIZE = 10_000  # taken from the official 60k training set

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
# Official MD5 checksums published by Zalando Research
MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
MIRRORS = [
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
]


# --------------------------------------------------------------------------- #
# Step 1: download + parse
# --------------------------------------------------------------------------- #
def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw() -> dict:
    """Download the 4 raw files if missing. Returns {filename: md5_status}."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    status = {}
    for fname in FILES.values():
        dest = RAW_DIR / fname
        if not dest.exists():
            for base in MIRRORS:
                try:
                    print(f"  downloading {fname} from {base}")
                    urllib.request.urlretrieve(base + fname, dest)
                    break
                except Exception as exc:  # try next mirror
                    print(f"    failed ({exc}); trying next mirror")
            else:
                raise RuntimeError(
                    f"Could not download {fname}. Download it manually from "
                    f"https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion "
                    f"and place it in {RAW_DIR}"
                )
        ok = md5sum(dest) == MD5[fname]
        status[fname] = "ok" if ok else "MISMATCH"
        if not ok:
            print(f"  WARNING: checksum mismatch for {fname}")
    return status


def read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 28, 28)


def read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


# --------------------------------------------------------------------------- #
# Step 2: split ONCE
# --------------------------------------------------------------------------- #
def make_split(y_train_full: np.ndarray, seed: int):
    """Stratified train/val split of the official training set. Returns indices."""
    idx = np.arange(len(y_train_full))
    train_idx, val_idx = train_test_split(
        idx, test_size=VAL_SIZE, stratify=y_train_full, random_state=seed, shuffle=True
    )
    return np.sort(train_idx), np.sort(val_idx)


def fingerprint(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Step 3: preprocessing parameters (TRAIN ONLY)
# --------------------------------------------------------------------------- #
def fit_preprocessing(X_train: np.ndarray):
    """Fit scalers on the training set only. Nothing here may see val/test."""
    x01 = X_train.astype(np.float32) / 255.0
    norm = {"mean": float(x01.mean()), "std": float(x01.std())}  # for the CNN
    scaler = StandardScaler().fit(x01.reshape(len(x01), -1))     # for sklearn models
    return norm, scaler


# --------------------------------------------------------------------------- #
# Step 4: integrity checks
# --------------------------------------------------------------------------- #
def run_checks(train_idx, val_idx, y_full, y_train, y_val, y_test, test_md5_ok):
    checks = {}
    checks["no_overlap_train_val"] = len(set(train_idx) & set(val_idx)) == 0
    checks["train_val_cover_official_train"] = (
        len(train_idx) + len(val_idx) == len(y_full)
    )
    checks["sizes_50000_10000_10000"] = (
        len(y_train), len(y_val), len(y_test)
    ) == (50_000, 10_000, 10_000)
    checks["val_is_balanced"] = bool(
        np.all(np.bincount(y_val, minlength=10) == VAL_SIZE // 10)
    )
    # stratification: class proportions in train within 0.1 pp of the full train set
    full_p = np.bincount(y_full, minlength=10) / len(y_full)
    train_p = np.bincount(y_train, minlength=10) / len(y_train)
    checks["train_stratified"] = bool(np.max(np.abs(full_p - train_p)) < 0.001)
    checks["official_test_set_intact"] = test_md5_ok
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    if not all(checks.values()):
        raise SystemExit("Integrity checks failed - do not distribute this split.")
    return checks


# --------------------------------------------------------------------------- #
# Step 5: EDA figures
# --------------------------------------------------------------------------- #
def make_figures(X_train, y_train, y_val, y_test):
    FIG_DIR.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    # 1) sample grid: 10 examples per class from the training set
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(10, 10, figsize=(11, 11.5))
    for c in range(10):
        pick = rng.choice(np.where(y_train == c)[0], 10, replace=False)
        for j, i in enumerate(pick):
            ax = axes[c, j]
            ax.imshow(X_train[i], cmap="gray")
            ax.axis("off")
            if j == 0:
                ax.set_title(CLASS_NAMES[c], fontsize=9, loc="left")
    fig.suptitle("Fashion-MNIST samples (training set, 10 per class)", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_sample_grid.png", dpi=130)
    plt.close(fig)

    # 2) class distribution per split
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.27
    x = np.arange(10)
    for k, (name, y) in enumerate([("Train (50,000)", y_train),
                                   ("Validation (10,000)", y_val),
                                   ("Test (10,000)", y_test)]):
        share = np.bincount(y, minlength=10) / len(y) * 100
        ax.bar(x + (k - 1) * w, share, w, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel("Share of split (%)")
    ax.set_ylim(0, 14)
    ax.axhline(10, color="grey", lw=0.8, ls="--")
    ax.set_title("Class distribution per split (balanced, 10% each)")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_class_distribution.png", dpi=130)
    plt.close(fig)

    # 3) mean image per class (shows which classes look alike)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
    for c, ax in enumerate(axes.ravel()):
        ax.imshow(X_train[y_train == c].mean(axis=0), cmap="gray")
        ax.set_title(CLASS_NAMES[c], fontsize=9)
        ax.axis("off")
    fig.suptitle("Mean image per class (training set)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_mean_images.png", dpi=130)
    plt.close(fig)

    # 4) pixel intensity histogram
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(X_train.ravel(), bins=64, color="#4c72b0", log=True)
    ax.set_xlabel("Pixel value (0-255)")
    ax.set_ylabel("Pixel count (log scale)")
    ax.set_title("Pixel intensity distribution (training set)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_pixel_histogram.png", dpi=130)
    plt.close(fig)

    # 5) augmentation preview (training-time only)
    from data_utils import augment_numpy  # local import to avoid a cycle at load
    fig, axes = plt.subplots(3, 8, figsize=(11, 4.6))
    rng = np.random.default_rng(1)
    for r, c in enumerate([1, 4, 9]):
        base = X_train[np.where(y_train == c)[0][0]]
        axes[r, 0].imshow(base, cmap="gray")
        axes[r, 0].set_title("original", fontsize=8)
        for j in range(1, 8):
            axes[r, j].imshow(augment_numpy(base, rng), cmap="gray")
            axes[r, j].set_title("augmented", fontsize=8)
        for a in axes[r]:
            a.axis("off")
    fig.suptitle("Training-time augmentation examples (random flip + shift)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_augmentation_examples.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(seed: int):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Downloading / verifying raw data")
    md5_status = download_raw()

    X_full = read_idx_images(RAW_DIR / FILES["train_images"])
    y_full = read_idx_labels(RAW_DIR / FILES["train_labels"])
    X_test = read_idx_images(RAW_DIR / FILES["test_images"])
    y_test = read_idx_labels(RAW_DIR / FILES["test_labels"])
    print(f"      official train: {X_full.shape}, official test: {X_test.shape}")

    print("[2/5] Splitting ONCE (stratified, seed=%d)" % seed)
    train_idx, val_idx = make_split(y_full, seed)
    X_train, y_train = X_full[train_idx], y_full[train_idx]
    X_val, y_val = X_full[val_idx], y_full[val_idx]

    print("[3/5] Fitting preprocessing on TRAIN only")
    norm, scaler = fit_preprocessing(X_train)
    print(f"      pixel mean={norm['mean']:.4f}  std={norm['std']:.4f}")

    print("[4/5] Integrity checks")
    test_ok = all(v == "ok" for v in md5_status.values())
    checks = run_checks(train_idx, val_idx, y_full, y_train, y_val, y_test, test_ok)

    print("[5/5] Saving outputs and figures")
    np.savez_compressed(
        OUT_DIR / "fashion_mnist_split.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
    )
    np.savez(OUT_DIR / "split_indices.npz",
             train_idx=train_idx, val_idx=val_idx)  # indices into official train set
    with open(OUT_DIR / "normalization.json", "w") as f:
        json.dump(norm, f, indent=2)
    joblib.dump(scaler, OUT_DIR / "standard_scaler.joblib")

    fp = fingerprint(train_idx, val_idx)
    report = {
        "dataset": "Fashion-MNIST (Zalando Research)",
        "image_shape": [28, 28], "channels": 1, "num_classes": 10,
        "class_names": CLASS_NAMES, "seed": seed,
        "split_fingerprint": fp,
        "sizes": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "class_counts": {
            "train": np.bincount(y_train, minlength=10).tolist(),
            "val": np.bincount(y_val, minlength=10).tolist(),
            "test": np.bincount(y_test, minlength=10).tolist(),
        },
        "normalization_train_only": norm,
        "raw_file_checksums": md5_status,
        "integrity_checks": checks,
    }
    with open(OUT_DIR / "split_report.json", "w") as f:
        json.dump(report, f, indent=2)

    make_figures(X_train, y_train, y_val, y_test)
    print(f"\nDone. Split fingerprint: {fp}")
    print("Everyone must see this same fingerprint (run: python verify_data.py).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    main(ap.parse_args().seed)
