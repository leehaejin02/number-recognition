import os
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "mnist_mlp_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "mnist_scaler.pkl")


def load_or_train_model():
    os.makedirs(MODELS_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        print("Loading saved model...")
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        print("Model loaded.")
        return model, scaler

    print("Downloading MNIST dataset (first run only)...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X, y = mnist.data.astype("float32"), mnist.target.astype("int")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Training neural network (~1-2 min)...")
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        max_iter=30,
        random_state=42,
        verbose=True,
        early_stopping=True,
        n_iter_no_change=5,
    )
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print(f"Test accuracy: {acc:.2%}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    return model, scaler
