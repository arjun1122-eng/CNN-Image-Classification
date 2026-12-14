# CNN Image Classification with TensorFlow

An educational image-classification project that builds a Convolutional Neural Network (CNN) from scratch using TensorFlow/Keras and the public CIFAR-10 dataset.

## Features

- CIFAR-10 dataset: 60,000 colour images in 10 categories.
- CNN with three convolutional layers/blocks, ReLU activations and max pooling.
- Data augmentation using random horizontal flipping, rotation and zoom.
- Batch normalization and dropout regularization.
- Training for at least 10 epochs, with validation-loss monitoring and early stopping.
- Evaluation using accuracy, precision, recall, F1-score and a confusion matrix.
- Streamlit interface for uploading an image and viewing predictions.

## Project structure

```text
CNN-Image-Classification/
├── app.py
├── data_loader.py
├── model.py
├── train.py
├── evaluate.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
└── results/
```

## Requirements

- Python 3.10 or 3.11 recommended
- pip
- Internet connection for the first CIFAR-10 download

## Run on Windows

Open Command Prompt or the VS Code terminal in this project folder.

1. Create and activate a virtual environment:

   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```

2. Install the dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Train the CNN (default maximum: 20 epochs; early stopping monitors validation loss):

   ```bash
   python train.py
   ```

   The first run downloads CIFAR-10 automatically. The best model is saved to `models/cnn_model.keras`. The training process is configured for at least 10 epochs.

4. Evaluate the model:

   ```bash
   python evaluate.py
   ```

   This prints the classification report and saves the report and confusion matrix in `results/`.

5. Launch the image-classification app:

   ```bash
   streamlit run app.py
   ```

   Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Evaluation

`evaluate.py` reports precision, recall, F1-score and support for each CIFAR-10 class, plus test loss and accuracy. It also saves `results/confusion_matrix.png`.

## Notes and limitations

- The model is trained on CIFAR-10 images, which are small 32×32 images.
- An uploaded image is resized to 32×32 before prediction. Predictions on unrelated photographs may not be reliable.
- Training time depends on your computer. A GPU can make training faster; CPU training may take longer.
- This is an educational project, not a production-grade computer vision system.
