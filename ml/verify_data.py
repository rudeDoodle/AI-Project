"""
verify_data.py -- run this after unzipping to confirm you have the team's split.

    python verify_data.py

Every teammate must see the SAME fingerprint as the one printed in
data/processed/split_report.json.  If it differs, do not train - re-extract the zip.
"""
import json

import numpy as np

from data_utils import PROC, load_splits, load_normalization, load_scaler, CLASS_NAMES
from preprocess import fingerprint


def main():
    d = load_splits()
    with open(PROC / "split_report.json") as f:
        rep = json.load(f)
    idx = np.load(PROC / "split_indices.npz")

    print("Shapes:")
    for k in ["X_train", "X_val", "X_test"]:
        print(f"  {k}: {d[k].shape}, dtype={d[k].dtype}")
    print("Class counts (train / val / test):")
    for c, name in enumerate(CLASS_NAMES):
        print(f"  {c} {name:12s} {np.sum(d['y_train']==c):5d} {np.sum(d['y_val']==c):5d} {np.sum(d['y_test']==c):5d}")

    fp = fingerprint(idx["train_idx"], idx["val_idx"])
    print(f"\nYour split fingerprint : {fp}")
    print(f"Expected fingerprint   : {rep['split_fingerprint']}")
    assert fp == rep["split_fingerprint"], "Split fingerprint mismatch!"

    norm = load_normalization()
    scaler = load_scaler()
    # compute in float64 so the comparison is not limited by float32 rounding
    x01 = d["X_train"].astype(np.float64) / 255.0
    assert abs(norm["mean"] - float(x01.mean())) < 1e-5, "normalization not from train set"
    assert np.allclose(scaler.mean_, x01.reshape(len(x01), -1).mean(0), atol=1e-6), \
        "scaler not fitted on train set"
    print("Normalization + scaler match the training set only.")
    print("\nAll good - you can train.")


if __name__ == "__main__":
    main()
