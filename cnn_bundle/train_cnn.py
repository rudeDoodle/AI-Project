"""Train and evaluate the custom Fashion-MNIST CNN.

Uses the team's shared split through data_utils.py:
  train 50,000 / validation 10,000 / test 10,000 (official test set),
  train-only normalization, augmentation (flip + shift) on train only.

Model selection (best epoch, early stopping) uses VALIDATION only.
The test set is evaluated exactly once, after training, with the best checkpoint.

    python train_cnn.py                       # baseline
    python train_cnn.py --tag no_aug --no-augment
    python train_cnn.py --tag 2blocks --blocks 2
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from cnn import FashionCNN, count_parameters
from fashion_project.data_utils import CLASS_NAMES, get_torch_loaders, set_seed

SEED = 42


def run_epoch(model, loader, criterion, device, optimizer=None,
              scheduler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += images.size(0)

    return total_loss / count, correct / count


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    predictions, labels = [], []
    for images, targets in loader:
        predictions.append(model(images.to(device)).argmax(1).cpu())
        labels.append(targets)
    return torch.cat(predictions).numpy(), torch.cat(labels).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--no-bn", action="store_true")
    parser.add_argument("--no-augment", action="store_true",
                        help="turn off train-time flip + shift augmentation")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--tag", default="baseline")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = get_torch_loaders(
        batch_size=args.batch_size,
        augment=not args.no_augment,
        seed=SEED,
    )
    print(
        f"device={device} | train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} test={len(test_loader.dataset)} | "
        f"augment={not args.no_augment}"
    )

    model = FashionCNN(
        num_classes=len(CLASS_NAMES),
        n_blocks=args.blocks,
        use_bn=not args.no_bn,
        dropout=args.dropout,
    ).to(device)
    print(f"parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc, best_epoch, bad_epochs = 0.0, 0, 0
    checkpoint = f"cnn_{args.tag}.pt"
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer, scheduler,
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(
            f"epoch {epoch:02d} | train loss {train_loss:.4f} "
            f"acc {train_acc:.4f} | val loss {val_loss:.4f} "
            f"acc {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc, best_epoch, bad_epochs = val_acc, epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stopping")
                break

    training_time = time.time() - start_time
    model.load_state_dict(torch.load(checkpoint, map_location=device))

    # ---- the single test-set evaluation ----
    inference_start = time.time()
    y_pred, y_true = predict(model, test_loader, device)
    inference_ms = (time.time() - inference_start) / len(y_true) * 1000

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro"
    )
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nbest epoch {best_epoch} (val acc {best_val_acc:.4f})")
    print(
        f"TEST accuracy {accuracy:.4f} | macro P {precision:.4f} "
        f"R {recall:.4f} F1 {f1:.4f}"
    )
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                digits=4))

    results = {
        "model": "FashionCNN",
        "tag": args.tag,
        "args": vars(args),
        "split": "data_utils (50k/10k/10k, fingerprint 26d632676b1e7bf1)",
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_acc": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "params": count_parameters(model),
        "train_time_s": training_time,
        "inference_ms_per_image": inference_ms,
        "confusion_matrix": cm.tolist(),
        "history": history,
    }
    with open(f"results_cnn_{args.tag}.json", "w", encoding="utf-8") as output:
        json.dump(results, output, indent=2)

    epochs = range(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set(xlabel="epoch", ylabel="loss", title="Loss")
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="validation")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy")
    for axis in axes:
        axis.axvline(best_epoch, color="grey", ls="--", lw=0.8)
        axis.legend()
        axis.grid(alpha=0.3)
    figure.suptitle(f"CNN learning curves ({args.tag})")
    figure.tight_layout()
    figure.savefig(f"curves_cnn_{args.tag}.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=axis, xticks_rotation=45, colorbar=False
    )
    axis.set_title(f"CNN confusion matrix – test set ({args.tag})")
    figure.tight_layout()
    figure.savefig(f"confusion_cnn_{args.tag}.png", dpi=150)
    plt.close(figure)
    print("saved: CNN results, curves, confusion matrix, checkpoint")


if __name__ == "__main__":
    main()