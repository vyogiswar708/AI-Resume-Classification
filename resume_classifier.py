import os
import json
import joblib
import numpy as np
from train_model import preprocess_nlp_text, train_and_save_model

class ResumeClassifier:
    def __init__(self, model_path: str = "models/resume_model.pkl"):
        if not os.path.exists(model_path):
            train_and_save_model()
        bundle = joblib.load(model_path)
        self.vectorizer = bundle["vectorizer"]
        self.lr_classifier = bundle["lr_classifier"]
        self.svm_classifier = bundle["svm_classifier"]

    def predict(self, raw_text: str, model_type: str = "Logistic Regression") -> dict:
        cleaned = preprocess_nlp_text(raw_text)
        vec = self.vectorizer.transform([cleaned])
        clf = self.lr_classifier if model_type == "Logistic Regression" else self.svm_classifier
        probs = clf.predict_proba(vec)[0]
        classes = clf.classes_
        ranked_idx = np.argsort(probs)[::-1]
        alternatives = [{"Category": classes[i], "Probability (%)": round(float(probs[i]) * 100, 2)} for i in ranked_idx[:6]]
        return {
            "model_used": model_type,
            "predicted_category": alternatives[0]["Category"],
            "confidence": alternatives[0]["Probability (%)"],
            "alternatives": alternatives,
        }

    @staticmethod
    def get_training_metrics(metrics_path: str = "models/model_metrics.json") -> dict:
        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}
