# CIFAR-10 Image Classification (CNN)

A Convolutional Neural Network that classifies 32×32 colour images into one of 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.

## Overview

This project covers an end-to-end image classification workflow: loading data, preprocessing, training a CNN with TensorFlow/Keras, evaluating it, and serving the saved model through an API.

CNNs suit image tasks because they learn visual features directly from pixels. Early layers tend to pick up edges and colours, while deeper layers combine them into shapes and object parts, so no manual feature engineering is needed.

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) is a standard computer vision benchmark.

| Property | Value |
|---|---|
| Total images | 60,000 |
| Training / test split | 50,000 / 10,000 |
| Image size | 32×32 pixels, RGB |
| Classes | 10, with 6,000 images each |

The low resolution makes this harder than it looks, especially for similar classes such as cat and dog, or automobile and truck.

## Workflow

1. **Load data:** get the CIFAR-10 training and test sets.
2. **Preprocess:** prepare the images and labels for the network.
3. **Build and train:** fit the CNN and track its learning curves.
4. **Evaluate:** check test performance and per-class errors.
5. **Save:** export the model as `cifar10_cnn_model.keras`.
6. **Serve:** load the saved model in the API to classify new images.

## Files

| File | Description |
|---|---|
| `CNN_Image_Classification.py` | Training and evaluation script |
| `CNN_API.py` | API for predictions with the trained model |
| `cifar10_cnn_model.keras` | Saved final trained model |
| `best_cnn_model.keras` | Best model checkpoint |
| `training_history.png` | Training curves |
| `confusion matrix.png` | Per-class confusion matrix |
| `prediction_results.png` | Sample predictions |

## Setup

Install the required libraries:

```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn pillow
```

If you are running the API, also install the web framework used in `CNN_API.py` (for example, FastAPI and Uvicorn if that is what your script imports).

## Usage

Train the model:

```bash
python CNN_Image_Classification.py
```

Run the API:

```bash
python CNN_API.py
```

## Results

The CNN model was trained for 12 epochs using the CIFAR-10 dataset and achieved the following results.

### Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy (Final Epoch) | 69.78% |
| Best Validation Accuracy | 75.64% |
| Test Accuracy | **74.11%** |
| Test Loss | 0.7510 |
| Total Parameters | 550,570 |
| Training Epochs | 12 |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Airplane | 0.79 | 0.76 | 0.78 | 1,000 |
| Automobile | 0.83 | 0.93 | 0.88 | 1,000 |
| Bird | 0.70 | 0.55 | 0.62 | 1,000 |
| Cat | 0.58 | 0.52 | 0.55 | 1,000 |
| Deer | 0.68 | 0.70 | 0.69 | 1,000 |
| Dog | 0.73 | 0.61 | 0.67 | 1,000 |
| Frog | 0.61 | 0.91 | 0.73 | 1,000 |
| Horse | 0.79 | 0.78 | 0.78 | 1,000 |
| Ship | 0.90 | 0.80 | 0.84 | 1,000 |
| Truck | 0.84 | 0.86 | 0.85 | 1,000 |
| **Overall accuracy** |  |  | **0.74** | **10,000** |
| **Macro average** | **0.75** | **0.74** | **0.74** | **10,000** |
| **Weighted average** | **0.75** | **0.74** | **0.74** | **10,000** |

### Training History

The model was trained for 12 epochs. Training accuracy improved throughout the training process, while validation accuracy reached its highest value of 75.64% at epoch 10.

![Training history](training_history.png)

### Confusion Matrix

The confusion matrix compares actual and predicted classes. Values away from the diagonal indicate classes that the model confuses.

![Confusion matrix](confusion%20matrix.png)

### Sample Predictions

Example test images with the model's predictions.

![Prediction results](prediction_results.png)

### Custom Image Prediction

The model was also tested with a custom image.

| Metric | Result |
|---|---|
| Predicted class | Cat |
| Prediction confidence | 60.28% |

### Saved Models

Both the best-performing checkpoint and the final trained model were successfully saved:

- `best_cnn_model.keras`
- `cifar10_cnn_model.keras`

## Limitations

- The model only knows these 10 classes, so any other object is still assigned to one of them.
- It learned from 32×32 images, so accuracy on real-world photos may be lower than on the test set.
- Some classes, particularly cat and bird, have lower F1-scores than others.

## Possible Improvements

- Tune data augmentation, dropout and batch normalization.
- Try transfer learning with a pretrained network.
- Improve performance on classes with lower precision, recall or F1-score.
- Add a simple web interface for image uploads.

## Author

[Srijan](https://github.com/Srijan1123)
