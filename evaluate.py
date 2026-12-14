"""Evaluate the trained CNN and save standard classification metrics."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from data_loader import load_cifar10

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "cnn_model.keras"
RESULTS_DIR = ROOT / "results"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python train.py` first.")

    RESULTS_DIR.mkdir(exist_ok=True)
    _, _, (x_test, y_test), class_names = load_cifar10()
    model = tf.keras.models.load_model(MODEL_PATH)

    loss, accuracy = model.evaluate(x_test, y_test, verbose=1)
    probabilities = model.predict(x_test, batch_size=128, verbose=1)
    predictions = np.argmax(probabilities, axis=1)

    report = classification_report(
        y_test, predictions, target_names=class_names, digits=4, zero_division=0
    )
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print("\nClassification report:\n")
    print(report)

    (RESULTS_DIR / "classification_report.txt").write_text(
        f"Test loss: {loss:.4f}\nTest accuracy: {accuracy:.4f}\n\n{report}",
        encoding="utf-8",
    )
    matrix = confusion_matrix(y_test, predictions)
    display = ConfusionMatrixDisplay(matrix, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(10, 10))
    display.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title("CIFAR-10 CNN Confusion Matrix")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    history_path = RESULTS_DIR / "training_history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history.get("accuracy", []), label="Training accuracy")
        ax.plot(history.get("val_accuracy", []), label="Validation accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Training and Validation Accuracy")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "training_history.png", dpi=160)
        plt.close(fig)

if __name__ == "__main__":
    main()
