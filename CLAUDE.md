# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A single-file handwritten digit recognizer built with Python. It trains a scikit-learn MLP neural network on the MNIST dataset and opens a Tkinter GUI where the user draws a digit with the mouse, then predicts it in real time.

## Running the App

```powershell
# With console window (shows errors):
python digit_recognizer.py

# Without console window (production-style):
pythonw digit_recognizer.pyw

# Via the provided batch file (no console, same as above):
숫자인식_실행.bat
```

First launch downloads the MNIST dataset and trains the model (~1–2 min). Subsequent launches load the cached model from `mnist_mlp_model.pkl` / `mnist_scaler.pkl`.

## Dependencies

```
numpy
pillow
scikit-learn
```

Install with: `pip install numpy pillow scikit-learn`

## Architecture

Everything lives in `digit_recognizer.py`. Three logical sections:

- **Model layer** (`load_or_train_model`): loads pickled model/scaler from disk, or fetches MNIST via `sklearn.datasets.fetch_openml`, trains an `MLPClassifier(hidden_layer_sizes=(256, 128))`, then pickles both to disk.
- **Preprocessing** (`preprocess_canvas`): converts the PIL drawing buffer → 28×28 grayscale array matching MNIST format. Key steps: bounding-box crop with padding → square → resize to 20×20 → pad to 28×28 (digit centred, matching MNIST's standard layout).
- **GUI** (`DigitRecognizerApp`): Tkinter app. Drawing uses a dual-buffer approach — strokes paint onto both the `tk.Canvas` widget (for display) and a `PIL.Image` (for prediction). Model loading runs in a daemon thread so the UI stays responsive on first launch.

## Key Constants

| Constant | Value | Purpose |
|---|---|---|
| `CANVAS_SIZE` | 280 | Drawing canvas pixel size |
| `IMG_SIZE` | 28 | MNIST image size |
| `MODEL_PATH` | `mnist_mlp_model.pkl` | Cached trained model |
| `SCALER_PATH` | `mnist_scaler.pkl` | Cached StandardScaler |

## Retraining the Model

Delete `mnist_mlp_model.pkl` and `mnist_scaler.pkl`, then relaunch. The app will re-download MNIST and retrain.
