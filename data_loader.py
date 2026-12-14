"""Load and prepare the CIFAR-10 image dataset."""
import tensorflow as tf

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

def load_cifar10(validation_size=5000):
    """Return normalized train/validation/test arrays and class names."""
    (x_train_full, y_train_full), (x_test, y_test) = (
        tf.keras.datasets.cifar10.load_data()
    )

    y_train_full = y_train_full.squeeze().astype("int32")
    y_test = y_test.squeeze().astype("int32")

    x_val = x_train_full[-validation_size:]
    y_val = y_train_full[-validation_size:]
    x_train = x_train_full[:-validation_size]
    y_train = y_train_full[:-validation_size]

    # Keep pixels in the 0-255 range; the model's Rescaling layer normalizes them.
    return (x_train, y_train), (x_val, y_val), (x_test, y_test), CLASS_NAMES
