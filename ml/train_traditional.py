# train_traditional.py  — run from project root:  python train_traditional.py
"""
Traditional ML track — Fashion-MNIST (HDD5040 Topic B).

Uses the team split + train-only scaler via data_utils.load_sklearn_data().
Selection is done on the validation set only; the test set is touched exactly
once, at the very end, for the final chosen model (brief section 4.2).

Outputs:
  models/traditional_model.joblib     final chosen pipeline (val-selected)
  results/traditional_metrics.json    val metrics for all candidates + test metrics
                                      for the chosen model + learning-curve arrays
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedShuffleSplit,
                                     learning_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from data_utils import CLASS_NAMES, load_sklearn_data, set_seed

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

MODEL_PATH = MODELS / "traditional_model.joblib"
METRICS_PATH = RESULTS / "traditional_metrics.json"


# helpers
def timed_predict(model, X):
    """Return (preds, elapsed_sec). Predict is called exactly once."""
    t0 = time.time()
    y = model.predict(X)
    return y, time.time() - t0


def val_metrics(y_val, y_val_pred):
    """Validation metrics — used for model selection. No test info here."""
    return {
        "val_accuracy": float(accuracy_score(y_val, y_val_pred)),
        "val_macro_f1": float(f1_score(y_val, y_val_pred, average="macro")),
    }


def test_metrics(y_test, y_test_pred):
    """Test metrics — called once, for the chosen final model only."""
    return {
        "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
        "test_macro_precision": float(precision_score(y_test, y_test_pred, average="macro")),
        "test_macro_recall": float(recall_score(y_test, y_test_pred, average="macro")),
        "test_macro_f1": float(f1_score(y_test, y_test_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, y_test_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_test_pred, target_names=CLASS_NAMES, output_dict=True
        ),
    }


def make_learning_curve(model, X, y, train_sizes, cv=3, seed=42):
    """Validation accuracy vs. training-set size (SVM's stand-in for learning curves)."""
    sizes, train_scores, val_scores = learning_curve(
        model, X, y,
        train_sizes=train_sizes,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        random_state=seed,
        shuffle=True,
    )
    return {
        "train_sizes": sizes.tolist(),
        "train_acc_mean": train_scores.mean(axis=1).tolist(),
        "train_acc_std": train_scores.std(axis=1).tolist(),
        "val_acc_mean": val_scores.mean(axis=1).tolist(),
        "val_acc_std": val_scores.std(axis=1).tolist(),
    }


# main
def main():
    set_seed(42)
    X_train, y_train, X_val, y_val, X_test, y_test = load_sklearn_data()
    print(f"train={X_train.shape}  val={X_val.shape}  test={X_test.shape}")

    candidate_results = []          # val-only metrics for all candidates
    fitted_models = {}              # name -> fitted model (kept for selection)

    # 1. Fast baselines (fit on full train, score on VAL only)
    baselines = {
        "logreg": LogisticRegression(max_iter=2000, C=1.0, random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "rf": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    }
    for name, m in baselines.items():
        t0 = time.time(); m.fit(X_train, y_train); fit_time = time.time() - t0
        y_val_pred, val_time = timed_predict(m, X_val)           # ONE predict on val
        r = {"model": name,
             "fit_time_sec": float(fit_time),
             "val_predict_time_sec": float(val_time)}
        r.update(val_metrics(y_val, y_val_pred))
        candidate_results.append(r)
        fitted_models[name] = m
        print(f"{name:8s} val_acc={r['val_accuracy']:.4f}  fit={fit_time:.1f}s")

    # 2. Tuned SVM (PCA + RBF). Tune on a stratified 10k subset of TRAIN,
    #    then refit the winning config on the FULL train set.
    sss = StratifiedShuffleSplit(n_splits=1, train_size=10000, random_state=42)
    sub_idx, _ = next(sss.split(X_train, y_train))
    X_sub, y_sub = X_train[sub_idx], y_train[sub_idx]
    print(f"tuning subset: {X_sub.shape} (stratified)")

    tune_pipe = Pipeline([
        ("pca", PCA(random_state=42)),
        ("svm", SVC(kernel="rbf", random_state=42)),
    ])
    grid = GridSearchCV(
        tune_pipe,
        {"pca__n_components": [0.90, 0.95, 0.99],
         "svm__C": [1, 10, 100],
         "svm__gamma": ["scale", 0.01, 0.001]},
        cv=3, scoring="f1_macro", n_jobs=-1, verbose=1,
    )
    t0 = time.time(); grid.fit(X_sub, y_sub); gs_time = time.time() - t0
    best_params = grid.best_params_
    print(f"GridSearch: {gs_time:.1f}s")
    print("Best SVM params:", best_params)
    print(f"Best SVM CV acc (10k subset): {grid.best_score_:.4f}")

    # Refit on FULL train. probability=True for the GUI's top-3 display.
    final_svm = Pipeline([
        ("pca", PCA(n_components=best_params["pca__n_components"], random_state=42)),
        ("svm", SVC(kernel="rbf",
                    C=best_params["svm__C"],
                    gamma=best_params["svm__gamma"],
                    probability=True,
                    random_state=42)),
    ])
    t0 = time.time(); final_svm.fit(X_train, y_train); fit_time = time.time() - t0
    y_val_pred, val_time = timed_predict(final_svm, X_val)       # ONE predict on val
    r = {"model": "svm_tuned",
         "fit_time_sec": float(fit_time),
         "val_predict_time_sec": float(val_time),
         "best_params": best_params}
    r.update(val_metrics(y_val, y_val_pred))
    candidate_results.append(r)
    fitted_models["svm_tuned"] = final_svm
    print(f"svm_tuned val_acc={r['val_accuracy']:.4f}  fit={fit_time:.1f}s")

    # 3. Select best on VALIDATION, then touch TEST exactly once
    best_name = max(candidate_results, key=lambda x: x["val_macro_f1"])["model"]
    best_model = fitted_models[best_name]
    print(f"\nSelected by validation: {best_name}")

    y_test_pred, test_time = timed_predict(best_model, X_test)   # ONE test touch
    final = {"model": best_name,
             "test_predict_time_sec": float(test_time)}
    final.update(test_metrics(y_test, y_test_pred))
    print(f"{best_name} test_acc={final['test_accuracy']:.4f} "
          f"macro_f1={final['test_macro_f1']:.4f}  infer={test_time:.2f}s")

    # 4. Save model + test metrics IMMEDIATELY (before the slow learning curve)
    joblib.dump(best_model, MODEL_PATH)
    payload = {
        "chosen_by_validation": best_name,
        "candidates_val_metrics": candidate_results,
        "chosen_model_test_metrics": final,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {MODEL_PATH}")
    print(f"Saved {METRICS_PATH}")
    print("Model and test metrics are safe. Learning curve may now take 1-3h; "
          "you can Ctrl-C safely if needed.")

    # 5. Learning curve (val accuracy vs train size) — slow, optional
    print("Computing learning curve for chosen model ...")
    try:
        lc = make_learning_curve(
            best_model, X_train, y_train,
            train_sizes=np.linspace(0.1, 1.0, 5),
            cv=3, seed=42,
        )
    except KeyboardInterrupt:
        print("Learning curve interrupted — model and metrics are already saved.")
        return
    payload["learning_curve"] = lc
    with open(METRICS_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Updated {METRICS_PATH} with learning curve")


if __name__ == "__main__":
    main()