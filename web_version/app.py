from flask import Flask, request, jsonify, render_template
from model import load_or_train_model
from preprocess import preprocess_image

app = Flask(__name__)

model, scaler = load_or_train_model()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    b64 = data.get("image", "")

    features = preprocess_image(b64)
    features_scaled = scaler.transform(features.reshape(1, -1))

    proba = model.predict_proba(features_scaled)[0]
    digit = int(proba.argmax())

    return jsonify({
        "digit": digit,
        "confidence": float(proba[digit]),
        "probabilities": proba.tolist(),
    })


if __name__ == "__main__":
    app.run(debug=True)
