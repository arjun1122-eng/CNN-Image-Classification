"""Train the CIFAR-10 CNN and save the best model and training history."""
import argparse
import json
from pathlib import Path
import tensorflow as tf

from data_loader import load_cifar10
from model import build_model

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

def main():
    parser = argparse.ArgumentParser(description="Train a CNN on CIFAR-10.")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Maximum epochs (minimum 10; early stopping may stop sooner).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()

    epochs = max(10, args.epochs)
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    (x_train, y_train), (x_val, y_val), _, _ = load_cifar10()
    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "cnn_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        shuffle=True,
    )

    history_path = RESULTS_DIR / "training_history.json"
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(history.history, handle, indent=2)

    print(f"Best model saved to: {MODEL_DIR / 'cnn_model.keras'}")
    print(f"Training history saved to: {history_path}")

if __name__ == "__main__":
    main()
