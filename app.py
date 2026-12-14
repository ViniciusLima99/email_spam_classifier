import pickle
from pathlib import Path

from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).parent
MAX_CHARS = 20_000


class SpamClassifier:
    def __init__(self, model_path=BASE_DIR / "models/model.pkl", vectorizer_path=BASE_DIR / "models/vectorizer.pkl"):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)

    def predict(self, text):
        features = self.vectorizer.transform([text])
        spam_probability = float(self.model.predict_proba(features)[0][1])
        return {
            "is_spam": spam_probability >= 0.5,
            "spam_probability": round(spam_probability, 4),
        }


def validate(text):
    if not isinstance(text, str) or not text.strip():
        return "Type or paste the email text."
    if len(text) > MAX_CHARS:
        return f"The text is too long (max {MAX_CHARS} characters)."
    return None


def create_app(classifier=None):
    app = Flask(__name__)
    classifier = classifier or SpamClassifier()

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.post("/predict")
    def predict():
        email = request.form.get("email", "")
        error = validate(email)
        if error:
            return render_template("index.html", error=error, email=email), 400
        return render_template("index.html", result=classifier.predict(email), email=email)

    @app.post("/api/predict")
    def predict_api():
        data = request.get_json(silent=True) or {}
        email = data.get("content")
        error = validate(email)
        if error:
            return jsonify({"error": error}), 400
        return jsonify(classifier.predict(email))

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
