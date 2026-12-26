"""
data_utils.py  --  the ONLY way the team should load Fashion-MNIST.
==================================================================

Everyone (traditional ML model, CNN, GUI) imports from here so that both models
use exactly the same train / validation / test samples and the same
train-only preprocessing.  Do NOT call train_test_split anywhere else.

Quick reference
---------------
Traditional ML (SVM, KNN, Random Forest, Logistic Regression...):
    from data_utils import load_sklearn_data
    X_train, y_train, X_val, y_val, X_test, y_test = load_sklearn_data()
    # X_* are float32, shape (N, 784), standardized with a scaler fitted on train only

Deep learning (PyTorch):
    from data_utils import get_torch_loaders
    train_loader, val_loader, test_loader = get_torch_loaders(batch_size=128)
    # images: (B, 1, 28, 28) float32, normalized with train mean/std
    # augmentation (random flip + shift) is applied to the TRAIN loader only

GUI / single image inference:
    from data_utils import preprocess_pil_image, CLASS_NAMES
    x = preprocess_pil_image(PIL.Image.open("shirt.jpg"))   # (1, 1, 28, 28) float32
    # and for sklearn models: x.reshape(1, -1) after sklearn_transform (see below)
"""

import json
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


# --------------------------------------------------------------------------- #
# Raw access
# --------------------------------------------------------------------------- #
def load_splits():
    """Return the raw uint8 splits: dict with X_train, y_train, X_val, y_val, X_test, y_test."""
    path = PROC / "fashion_mnist_split.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Use the shared zip as-is, or run `python preprocess.py` once."
        )
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def load_normalization():
    """Train-only pixel mean/std (on the 0-1 scale)."""
    with open(PROC / "normalization.json") as f:
        return json.load(f)


def load_scaler():
    """StandardScaler fitted on the flattened TRAIN set only."""
    return joblib.load(PROC / "standard_scaler.joblib")


def set_seed(seed: int = 42):
    """Seed python / numpy / torch (if installed) for reproducible training."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Traditional ML
# --------------------------------------------------------------------------- #
def sklearn_transform(images_uint8: np.ndarray) -> np.ndarray:
    """uint8 images (N,28,28) -> flattened, standardized float32 (N,784) using the TRAIN scaler."""
    x = images_uint8.reshape(len(images_uint8), -1).astype(np.float32) / 255.0
    return load_scaler().transform(x).astype(np.float32)


def load_sklearn_data():
    """Return X_train, y_train, X_val, y_val, X_test, y_test ready for scikit-learn."""
    d = load_splits()
    scaler = load_scaler()

    def f(x):
        x = x.reshape(len(x), -1).astype(np.float32) / 255.0
        return scaler.transform(x).astype(np.float32)

    return (f(d["X_train"]), d["y_train"], f(d["X_val"]), d["y_val"],
            f(d["X_test"]), d["y_test"])


# --------------------------------------------------------------------------- #
# Augmentation (training set only)
# --------------------------------------------------------------------------- #
def augment_numpy(img: np.ndarray, rng: np.random.Generator, pad: int = 2) -> np.ndarray:
    """Random horizontal flip (p=0.5) + random shift up to `pad` pixels. img: (28,28) uint8."""
    if rng.random() < 0.5:
        img = img[:, ::-1]
    padded = np.pad(img, pad, mode="constant")
    dy, dx = rng.integers(0, 2 * pad + 1, size=2)
    return padded[dy:dy + 28, dx:dx + 28]


# --------------------------------------------------------------------------- #
# PyTorch
# --------------------------------------------------------------------------- #
def get_torch_loaders(batch_size: int = 128, augment: bool = True,
                      num_workers: int = 0, seed: int = 42):
    """
    Return (train_loader, val_loader, test_loader).

    * Images are normalized with the TRAIN mean/std.
    * `augment=True` applies random flip + shift to the TRAIN loader ONLY.
    * Validation and test loaders are never augmented and never shuffled.
    """
    import torch
    from torch.utils.data import DataLoader, Dataset

    d = load_splits()
    norm = load_normalization()
    mean, std = norm["mean"], norm["std"]

    class FashionDS(Dataset):
        def __init__(self, X, y, train_aug):
            self.X, self.y, self.aug = X, y, train_aug
            self.rng = np.random.default_rng(seed)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            img = self.X[i]
            if self.aug:
                img = augment_numpy(img, self.rng)
            x = (img.astype(np.float32) / 255.0 - mean) / std
            return torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0), int(self.y[i])

    g = torch.Generator().manual_seed(seed)
    train_ds = FashionDS(d["X_train"], d["y_train"], augment)
    val_ds = FashionDS(d["X_val"], d["y_val"], False)
    test_ds = FashionDS(d["X_test"], d["y_test"], False)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, generator=g),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )


# --------------------------------------------------------------------------- #
# GUI / single-image inference
# --------------------------------------------------------------------------- #
def preprocess_pil_image(pil_img, for_torch: bool = True):
    """
    Convert any user-supplied PIL image into the format the models were trained on:
    grayscale -> 28x28 -> (auto-invert if background is light) -> normalize.

    Fashion-MNIST items are LIGHT on a DARK background. Photos usually have a
    light background, so we invert when the image corner/border is bright.

    Returns:
        for_torch=True : float32 array (1, 1, 28, 28), train mean/std normalized
        for_torch=False: float32 array (1, 784), standardized with the train scaler
    """
    from PIL import Image

    img = pil_img.convert("L")
    # keep aspect ratio: fit into 28x28, pad with the background colour
    img.thumbnail((28, 28), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    bg = int(np.median(border))
    if bg > 127:
        arr = 255 - arr
        bg = 255 - bg
    canvas = np.full((28, 28), bg, dtype=np.uint8)
    h, w = arr.shape
    canvas[(28 - h) // 2:(28 - h) // 2 + h, (28 - w) // 2:(28 - w) // 2 + w] = arr

    if for_torch:
        norm = load_normalization()
        x = (canvas.astype(np.float32) / 255.0 - norm["mean"]) / norm["std"]
        return x.reshape(1, 1, 28, 28)
    return sklearn_transform(canvas[None])
