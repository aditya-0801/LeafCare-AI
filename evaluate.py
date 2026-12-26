"""Evaluate the saved model on the same validation split used in train.py.
Usage: python evaluate.py --data_dir data
Writes models/metrics.json, models/classification_report.txt, models/confusion_matrix.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from train import load_datasets
from utils import MODEL_DIR, MODEL_PATH


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--val_split", type=float, default=0.2)
    args = p.parse_args()

    _, val_ds, class_names = load_datasets(args.data_dir, args.batch_size, args.val_split)
    model = keras.models.load_model(MODEL_PATH)

    y_true, y_pred = [], []
    for images, labels in val_ds:
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(model.predict(images, verbose=0), axis=1))
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc = float((y_true == y_pred).mean())
    report = classification_report(y_true, y_pred, labels=range(len(class_names)),
                                   target_names=class_names, zero_division=0)
    print(f"Validation accuracy: {acc:.4f}\n"); print(report)
    (MODEL_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump({"validation_accuracy": acc, "num_images": int(len(y_true)),
                   "num_classes": len(class_names)}, f, indent=2)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 0.45),) * 2)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6); ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix")
    fig.tight_layout(); fig.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150)

    # Most common mistakes: useful to write about in your README / interviews
    pairs = [(cm[i, j], class_names[i], class_names[j]) for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j]]
    print("\nTop confusions (count, true -> predicted):")
    for n, t, pr in sorted(pairs, reverse=True)[:10]:
        print(f"  {n:4d}  {t}  ->  {pr}")


if __name__ == "__main__":
    main()
