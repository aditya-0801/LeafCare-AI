"""Train a plant-disease classifier with transfer learning (MobileNetV2).

Expected data layout (PlantVillage style, one folder per class):
    data/
      Tomato___Early_blight/  img1.jpg ...
      Tomato___healthy/       ...
Usage:
    python train.py --data_dir data --epochs 8 --fine_tune_epochs 5
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from utils import IMG_SIZE, MODEL_DIR

SEED = 42


def load_datasets(data_dir, batch_size, val_split):
    common = dict(validation_split=val_split, seed=SEED, image_size=IMG_SIZE,
                  batch_size=batch_size, label_mode="int")
    train_ds = keras.utils.image_dataset_from_directory(data_dir, subset="training", **common)
    val_ds = keras.utils.image_dataset_from_directory(data_dir, subset="validation", **common)
    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(1000, seed=SEED).prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    return train_ds, val_ds, class_names


def build_model(num_classes, weights):
    augment = keras.Sequential(
        [layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.15),
         layers.RandomZoom(0.15), layers.RandomContrast(0.15)],
        name="augmentation",
    )  # augmentation layers are only active while training
    base = keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False,
                                          weights=None if weights == "none" else "imagenet")
    base.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))          # raw pixels 0-255
    x = augment(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)         # MobileNetV2 expects [-1, 1]
    x = base(x, training=False)                           # keeps BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def plot_history(histories, path):
    acc = sum((h.history["accuracy"] for h in histories), [])
    val = sum((h.history["val_accuracy"] for h in histories), [])
    loss = sum((h.history["loss"] for h in histories), [])
    vloss = sum((h.history["val_loss"] for h in histories), [])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(acc, label="train"); ax[0].plot(val, label="validation"); ax[0].set_title("Accuracy")
    ax[1].plot(loss, label="train"); ax[1].plot(vloss, label="validation"); ax[1].set_title("Loss")
    if len(histories) > 1:
        for a in ax: a.axvline(len(histories[0].history["loss"]) - 0.5, ls="--", c="gray")
    for a in ax: a.set_xlabel("epoch"); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--epochs", type=int, default=8, help="epochs with the base model frozen")
    p.add_argument("--fine_tune_epochs", type=int, default=5, help="epochs after unfreezing the top layers")
    p.add_argument("--unfreeze_layers", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--val_split", type=float, default=0.2)
    p.add_argument("--weights", choices=["imagenet", "none"], default="imagenet",
                   help="use 'none' only for a quick offline smoke test")
    args = p.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    train_ds, val_ds, class_names = load_datasets(args.data_dir, args.batch_size, args.val_split)
    print(f"{len(class_names)} classes found.")
    model, base = build_model(len(class_names), args.weights)

    ckpt = keras.callbacks.ModelCheckpoint(MODEL_DIR / "plant_model.keras", monitor="val_accuracy",
                                           save_best_only=True, verbose=1)
    early = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)

    # Phase 1: train only the new classification head
    compile_model(model, 1e-3)
    histories = [model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=[ckpt, early])]

    # Phase 2: fine-tune the top layers of the base model with a small learning rate
    if args.fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers[:-args.unfreeze_layers]:
            layer.trainable = False
        compile_model(model, 1e-5)
        histories.append(model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs,
                                   callbacks=[ckpt, early]))

    if not (MODEL_DIR / "plant_model.keras").exists():
        model.save(MODEL_DIR / "plant_model.keras")
    with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    plot_history(histories, MODEL_DIR / "training_curves.png")
    print(f"Saved model, class names and training curves in {MODEL_DIR}/")


if __name__ == "__main__":
    main()
