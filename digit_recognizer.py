"""
Handwritten Digit Recognizer
- Trains a neural network (MLP) on the MNIST dataset
- Opens a GUI canvas where the user can draw digits with the mouse
- Predicts the drawn digit with confidence scores
"""

import os
import pickle
import threading
import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

MODEL_PATH = "mnist_mlp_model.pkl"
SCALER_PATH = "mnist_scaler.pkl"
CANVAS_SIZE = 280
IMG_SIZE = 28


# ── Model training ────────────────────────────────────────────────────────────

def load_or_train_model(status_var):
    """Return a trained (model, scaler) pair, loading from disk if already saved."""
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        status_var.set("Loading saved model...")
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        status_var.set("Model loaded. Draw a digit!")
        return model, scaler

    status_var.set("Downloading MNIST dataset (first run only)...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X, y = mnist.data.astype("float32"), mnist.target.astype("int")

    status_var.set("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    status_var.set("Scaling features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    status_var.set("Training neural network (this takes ~1–2 min)...")
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        max_iter=30,
        random_state=42,
        verbose=False,
        early_stopping=True,
        n_iter_no_change=5,
    )
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    status_var.set(f"Training done! Test accuracy: {acc:.2%}. Draw a digit!")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    return model, scaler


# ── Image preprocessing ───────────────────────────────────────────────────────

def preprocess_canvas(pil_img):
    """
    Convert the drawn canvas to a 28×28 feature vector matching MNIST format.
    Steps: crop to bounding box → make square → resize to 20×20 → pad to 28×28.
    MNIST format: white digit (255) on black background (0) — no inversion needed.
    """
    gray = pil_img.convert("L")

    bbox = gray.getbbox()  # bounding box of non-zero (drawn) pixels
    if bbox is None:
        return np.zeros(784, dtype="float32")

    # Crop with padding so the digit doesn't touch the edges
    pad = 20
    left  = max(0, bbox[0] - pad)
    top   = max(0, bbox[1] - pad)
    right  = min(CANVAS_SIZE, bbox[2] + pad)
    bottom = min(CANVAS_SIZE, bbox[3] + pad)
    cropped = gray.crop((left, top, right, bottom))

    # Make the crop square (centre the shorter side)
    w, h = cropped.size
    size = max(w, h)
    square = Image.new("L", (size, size), 0)
    square.paste(cropped, ((size - w) // 2, (size - h) // 2))

    # MNIST standard: digit occupies a 20×20 region centred in 28×28
    resized = square.resize((20, 20), Image.LANCZOS)
    padded = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    padded.paste(resized, (4, 4))

    arr = np.array(padded, dtype="float32").flatten()
    return arr


# ── GUI application ───────────────────────────────────────────────────────────

class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognizer")
        self.root.resizable(False, False)

        self.model = None
        self.scaler = None
        self.drawing = False

        # PIL image used as the off-screen drawing buffer
        self.pil_image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "black")
        self.pil_draw = ImageDraw.Draw(self.pil_image)

        self._build_ui()
        self._start_model_loading()

    # ── UI layout ─────────────────────────────────────────────────────────────

    def _build_ui(self):
        pad = {"padx": 10, "pady": 5}

        # Status label at the top
        self.status_var = tk.StringVar(value="Initializing...")
        status_lbl = tk.Label(
            self.root, textvariable=self.status_var,
            font=("Segoe UI", 10), fg="#555"
        )
        status_lbl.pack(**pad)

        # Drawing canvas
        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_SIZE, height=CANVAS_SIZE,
            bg="black", cursor="crosshair"
        )
        self.canvas.pack(padx=10, pady=5)
        self.canvas.bind("<B1-Motion>", self._on_draw)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-1>", self._on_click)

        # Prediction label
        self.pred_var = tk.StringVar(value="?")
        pred_lbl = tk.Label(
            self.root, textvariable=self.pred_var,
            font=("Segoe UI", 64, "bold"), fg="#00BFFF", bg="#1a1a2e"
        )
        pred_lbl.pack(fill="x", padx=10)

        # Confidence bar frame
        conf_frame = tk.Frame(self.root)
        conf_frame.pack(fill="x", padx=10, pady=5)

        self.bars = []
        self.bar_labels = []
        for digit in range(10):
            row = tk.Frame(conf_frame)
            row.pack(fill="x", pady=1)

            lbl = tk.Label(row, text=str(digit), width=2, font=("Segoe UI", 9, "bold"))
            lbl.pack(side="left")

            bar = ttk.Progressbar(row, maximum=100, length=200, mode="determinate")
            bar.pack(side="left", padx=4)

            pct = tk.Label(row, text="0%", width=5, font=("Segoe UI", 9))
            pct.pack(side="left")

            self.bars.append(bar)
            self.bar_labels.append(pct)

        # Buttons
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        tk.Button(
            btn_frame, text="Predict", font=("Segoe UI", 11),
            bg="#0078D7", fg="white", width=10,
            command=self._predict
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame, text="Clear", font=("Segoe UI", 11),
            bg="#E74C3C", fg="white", width=10,
            command=self._clear
        ).pack(side="left", padx=5)

        tk.Label(
            self.root,
            text="Draw a digit (0–9) in the black canvas above",
            font=("Segoe UI", 9), fg="#888"
        ).pack(pady=(0, 10))

    # ── Model loading (background thread) ─────────────────────────────────────

    def _start_model_loading(self):
        def worker():
            self.model, self.scaler = load_or_train_model(self.status_var)
        threading.Thread(target=worker, daemon=True).start()

    # ── Drawing callbacks ──────────────────────────────────────────────────────

    def _on_click(self, event):
        self.drawing = True
        self._paint(event.x, event.y)

    def _on_draw(self, event):
        if self.drawing:
            self._paint(event.x, event.y)

    def _on_release(self, event):
        self.drawing = False
        if self.model is not None:
            self._predict()

    def _paint(self, x, y):
        r = 12  # brush radius
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.pil_draw.ellipse([x - r, y - r, x + r, y + r], fill="white")

    # ── Prediction ─────────────────────────────────────────────────────────────

    def _predict(self):
        if self.model is None:
            self.status_var.set("Model is still loading, please wait...")
            return

        features = preprocess_canvas(self.pil_image)
        features_scaled = self.scaler.transform(features.reshape(1, -1))

        proba = self.model.predict_proba(features_scaled)[0]
        digit = int(np.argmax(proba))
        confidence = proba[digit]

        self.pred_var.set(str(digit))
        self.status_var.set(f"Predicted: {digit}  (confidence {confidence:.1%})")

        for i, (bar, lbl) in enumerate(zip(self.bars, self.bar_labels)):
            pct = proba[i] * 100
            bar["value"] = pct
            lbl["text"] = f"{pct:.1f}%"
            # Highlight the winning bar
            style = "Accent.Horizontal.TProgressbar" if i == digit else "Horizontal.TProgressbar"
            bar["style"] = style

    # ── Clear canvas ───────────────────────────────────────────────────────────

    def _clear(self):
        self.canvas.delete("all")
        self.pil_image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "black")
        self.pil_draw = ImageDraw.Draw(self.pil_image)
        self.pred_var.set("?")
        self.status_var.set("Canvas cleared. Draw a digit!")
        for bar, lbl in zip(self.bars, self.bar_labels):
            bar["value"] = 0
            lbl["text"] = "0%"


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    root.configure(bg="#1a1a2e")

    # Style the progress bars
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Horizontal.TProgressbar", troughcolor="#333", background="#555")
    style.configure("Accent.Horizontal.TProgressbar", troughcolor="#333", background="#00BFFF")

    app = DigitRecognizerApp(root)
    root.mainloop()
