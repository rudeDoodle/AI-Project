# HDD5040 Course Project – Topic B: Fashion Item Recognition

**Day 1 hand-off: Data & Preprocessing**
Everything in this folder is ready to use. You do **not** need to re-run the preprocessing – the processed data, the split and the fitted scalers are already included.

> **Golden rule:** load data **only** through `data_utils.py`. Never call `train_test_split` yourself, never refit a scaler. This is what guarantees that both models use exactly the same samples (a hard requirement of the project brief, section 4.2).

---

## 1. Quick start (5 minutes)

```bash
# 1. unzip, then open a terminal inside the folder
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt     # for PyTorch, use the command from https://pytorch.org if you have a GPU

# 2. confirm you have the team's split (this command format is for Windows)
python .\ml\verify_data.py
```

`verify_data.py` must end with **"All good – you can train."** and print the fingerprint **`26d632676b1e7bf1`**. If the fingerprint differs, re-extract the zip – do not train.

---

## 2. What is in the repo

| Path | What it is |
|---|---|
| `ml/data_utils.py` | **Use this.** Loaders for scikit-learn and PyTorch, GUI image preprocessing, seed helper |
| `ml/preprocess.py` | The script that produced everything (download → split → fit scalers → figures). Only re-run if the data folder is lost |
| `ml/verify_data.py` | Sanity check that your copy matches the team split |
| `ml/data/` | Data related to the preprocessing |
| `ml/data/fashion_mnist_split.npz` | The split: `X_train/y_train` (50,000), `X_val/y_val` (10,000), `X_test/y_test` (10,000), uint8 images 28×28 |
| `ml/data/split_indices.npz` | Indices of the train/val images inside the official 60k training set (for the report / audit) |
| `ml/data/normalization.json` | Pixel mean/std computed on **train only** (for the CNN) |
| `ml/data/standard_scaler.joblib` | `StandardScaler` fitted on **train only** (for SVM/KNN/LogReg…) |
| `ml/data/split_report.json` | Sizes, class counts, checksums, integrity-check results |
| `figures/` | EDA figures for the report (sample grid, class distribution, mean images, pixel histogram, augmentation examples) |
| `gui/` | Streamlit ClosetAI app for running both trained models and managing a local clothing inventory |
| `models/` | CNN and traditional ML models |
| `results/` | Results from the CNN and traditional model separately |

The raw download (`data/raw/`) is not included to keep the zip small. `preprocess.py` re-downloads it automatically if ever needed.

## Run the GUI

From the repository root, create and activate a virtual environment, install
`requirements.txt`, then launch the app:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run gui/app.py
```

The GUI loads the CNN checkpoint and traditional model from `models/`, along
with their matching train-fitted normalization and scaler artifacts. If Windows
Code Integrity blocks a scikit-learn extension, the CNN remains usable and the
traditional-model error is shown in the app.

### Current CNN checkpoint and report results

The GUI uses `models/cnn_strict_no_tta.pt`, a separately trained improved CNN.
Its matching architecture is in `ml/cnn_improved.py`; the original baseline
checkpoint and architecture remain available as `models/cnn_fashion_mnist.pt`
and `ml/cnn.py`. The strict run used training-only augmentation and no
test-time augmentation for validation or final testing.

On the shared 50,000/10,000/10,000 split (fingerprint
`26d632676b1e7bf1`), the strict CNN selected epoch 59 of 60 using validation
accuracy (95.18%) and achieved 94.63% test accuracy and 94.61% macro-F1. The
validation-selected PCA-RBF SVM achieved 89.18% test accuracy and 89.13%
macro-F1 on that split. Detailed metrics are in
`results/cnn_strict_no_tta.json` and `results/traditional_metrics.json`;
learning curves and confusion matrices are in `figures/`. A report-ready
abstract, methodology, results summary, and expanded discussion are in
`REPORT_DRAFT.md`.

The CNN inference path was smoke-tested with the strict checkpoint. The
traditional model's stored test metrics are available, but its runtime GUI
inference remains unverified in environments where Windows Code Integrity
blocks the required scikit-learn extension.

---

## 3. Dataset information (for the submission's "Dataset Information" item)

- **Name:** Fashion-MNIST (Zalando Research, 2017)
- **Source / download:** <https://github.com/zalandoresearch/fashion-mnist> (files in `data/fashion/`). `preprocess.py` downloads them automatically and verifies their MD5 checksums.
- **Content:** 70,000 grayscale 28×28 images of Zalando clothing items, 10 classes:
  `0 T-shirt/top · 1 Trouser · 2 Pullover · 3 Dress · 4 Coat · 5 Sandal · 6 Shirt · 7 Sneaker · 8 Bag · 9 Ankle boot`
- **Format:** IDX binary files, pixel values 0–255 (uint8). Labels are integers 0–9. No bounding boxes/annotations – this is pure classification.
- **Balance:** perfectly balanced – 7,000 images per class overall.

### Split (done once, seed 42)

| Subset | Size | Per class | Source |
|---|---|---|---|
| Train | 50,000 | 5,000 | official train set, stratified |
| Validation | 10,000 | 1,000 | official train set, stratified |
| Test | 10,000 | 1,000 | **official test set, untouched** |

**Why not 70/15/15?** The brief says to use the official partition when one exists. Fashion-MNIST has an official 60k/10k split, so we keep the official 10k test set and split the 60k training set once (stratified) into 50k/10k. This gives 71% / 14% / 14% – effectively the recommended ratio, but with the benchmark's standard test set, so our results are comparable with published numbers. State this choice in the report.

### Preprocessing

| Step | Applied to | Fitted on |
|---|---|---|
| Scale pixels to [0, 1] | all splits | – (fixed constant) |
| **CNN:** normalize with `(x − 0.2863) / 0.3532` | all splits | **train only** |
| **sklearn models:** flatten to 784 features + `StandardScaler` | all splits | **train only** |
| **CNN augmentation:** random horizontal flip (p = 0.5) + random shift of up to 2 px | **train only** | – |

No noise removal is needed: the images are already clean, centered and size-normalized. Augmentation is **off** for validation and test, and off by default for the sklearn data.

### Known limitations (good material for the Discussion section)

- Images are low-resolution (28×28) and centered on a black background, with a very consistent style. Real product photos (what a GUI user will upload) look different, so GUI predictions on arbitrary photos will be less accurate than test-set accuracy. `preprocess_pil_image()` converts photos (grayscale, resize, auto-invert light backgrounds) to reduce this gap, but it does not remove it.
- Several classes are visually similar (**Shirt / T-shirt / Pullover / Coat**) – expect most errors there. See `figures/03_mean_images.png`.
- Horizontal flip is safe for clothing; vertical flips or large rotations are not and are not used.

---

## 4. How each role uses the data

### Model Development / Experiment – Matei & Lilla

```python
from data_utils import load_sklearn_data, get_torch_loaders, set_seed
set_seed(42)

# Traditional ML model (SVM, KNN, Random Forest, Logistic Regression...)
X_train, y_train, X_val, y_val, X_test, y_test = load_sklearn_data()   # (N, 784) float32, standardized

# Deep learning model (your own CNN/MLP in PyTorch)
train_loader, val_loader, test_loader = get_torch_loaders(batch_size=128)
for images, labels in train_loader:        # images: (B, 1, 28, 28), labels: (B,)
    ...
```

Rules to follow (from the brief):
1. Tune hyperparameters and pick the final configuration with the **validation** set only.
2. Touch the **test** set exactly once per model, at the very end, for the final numbers.
3. Report accuracy, macro precision / recall / F1, confusion matrix, learning curves, training time and inference time for **both** models on the same test set.
4. The CNN must be your own architecture (no pretrained / model-zoo networks).
5. Use `random_state=42` / `set_seed(42)` so results are reproducible.
6. Practical tip: kernel SVM on all 50k × 784 samples is slow. If needed, tune hyperparameters on a subset of the *training* set, then fit the final model on the full training set. PCA is allowed, but fit it on train only.

Class names for plots: `from data_utils import CLASS_NAMES`.

### GUI & System Development – Inthuja

```python
from PIL import Image
from data_utils import preprocess_pil_image, CLASS_NAMES

img = Image.open(path)
x = preprocess_pil_image(img)                    # torch input: float32 (1, 1, 28, 28)
x_ml = preprocess_pil_image(img, for_torch=False)  # sklearn input: float32 (1, 784)
# -> model(torch.from_numpy(x)) / sk_model.predict(x_ml)
```

The GUI must support: load image → display image → run recognition → show predicted class. Showing the top-3 class probabilities from both models side-by-side makes a good demo. For a reliable demo, include a few sample images from the test set (e.g., export some with `Image.fromarray(X_test[i])`).

### Report – everyone

Reusable material for **Dataset and Preprocessing** and **Experimental Setup**:
- Figures: `figures/01_sample_grid.png`, `02_class_distribution.png`, `03_mean_images.png`, `04_pixel_histogram.png`, `05_augmentation_examples.png`
- Numbers: `data/processed/split_report.json`
- Tables and wording: section 3 above

**Declaration of AI usage:** the report requires one. The preprocessing pipeline (`preprocess.py`, `data_utils.py`, `verify_data.py`, this README) was drafted with Claude (Anthropic's AI assistant) and then run and checked by the team. Add this, plus however you use AI for your own parts.

---

## 5. Integrity guarantees (and how they are checked)

`preprocess.py` refuses to write output unless all of these pass, and `verify_data.py` re-checks the key ones:

- train and validation indices do not overlap and together equal the official 60k training set
- sizes are exactly 50,000 / 10,000 / 10,000
- validation is balanced (1,000 per class) and train class proportions match the full training set
- the official test files match their published MD5 checksums (test set untouched)
- the pixel mean/std and `StandardScaler` come from the training set only
- augmentation exists only in the training loader

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: ...fashion_mnist_split.npz` | You are not running from the project folder, or the zip was not fully extracted |
| `verify_data.py` fingerprint mismatch | Re-extract the zip. Do not run `preprocess.py` with another `--seed` |
| `ModuleNotFoundError: torch` | Install PyTorch (see requirements.txt). The sklearn side works without it |
| Want to regenerate everything | `python preprocess.py` (needs internet once; output is deterministic and gives the same fingerprint) |
