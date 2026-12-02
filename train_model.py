import os
import re
import json
import joblib
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from dataset_generator import validate_datasets, generate_job_descriptions

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

os.makedirs("models", exist_ok=True)
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

def preprocess_nlp_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-zA-Z+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    lemmatized = [LEMMATIZER.lemmatize(tok) for tok in tokens if tok not in STOP_WORDS and len(tok) > 1]
    return " ".join(lemmatized)

def train_and_save_model(resume_csv: str = "datasets/UpdatedResumeDataSet.csv", model_output: str = "models/resume_model.pkl", metrics_output: str = "models/model_metrics.json") -> dict:
    if not os.path.exists("datasets/job_descriptions.csv"):
        generate_job_descriptions()
    status = validate_datasets(resume_csv=resume_csv)
    if not status["resume_dataset_valid"]:
        raise FileNotFoundError("Dataset validation failed:\n" + "\n".join(status["errors"]))

    df = pd.read_csv(resume_csv)
    df.dropna(subset=["Resume", "Category"], inplace=True)
    df.drop_duplicates(subset=["Resume"], inplace=True)
    df["Cleaned_Resume"] = df["Resume"].apply(preprocess_nlp_text)

    X = df["Cleaned_Resume"]
    y = df["Category"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    lr_model = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
    lr_model.fit(X_train_tfidf, y_train)
    y_pred_lr = lr_model.predict(X_test_tfidf)

    svm_model = SVC(kernel="linear", probability=True, random_state=42)
    svm_model.fit(X_train_tfidf, y_train)
    y_pred_svm = svm_model.predict(X_test_tfidf)

    lr_acc = accuracy_score(y_test, y_pred_lr)
    lr_prec, lr_rec, lr_f1, _ = precision_recall_fscore_support(y_test, y_pred_lr, average="weighted", zero_division=0)
    svm_acc = accuracy_score(y_test, y_pred_svm)
    svm_prec, svm_rec, svm_f1, _ = precision_recall_fscore_support(y_test, y_pred_svm, average="weighted", zero_division=0)

    labels = sorted(list(y.unique()))
    cm = confusion_matrix(y_test, y_pred_lr, labels=labels).tolist()

    metrics = {
        "dataset_size": int(len(df)),
        "num_categories": int(len(labels)),
        "categories": labels,
        "logistic_regression": {"accuracy": round(lr_acc * 100, 2), "precision": round(lr_prec * 100, 2), "recall": round(lr_rec * 100, 2), "f1_score": round(lr_f1 * 100, 2)},
        "svm_comparison": {"accuracy": round(svm_acc * 100, 2), "precision": round(svm_prec * 100, 2), "recall": round(svm_rec * 100, 2), "f1_score": round(svm_f1 * 100, 2)},
        "confusion_matrix": {"labels": labels, "matrix": cm},
    }

    joblib.dump({"vectorizer": tfidf, "lr_classifier": lr_model, "svm_classifier": svm_model}, model_output)
    with open(metrics_output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[DONE] Logistic Regression -> Accuracy: {metrics['logistic_regression']['accuracy']}% | F1: {metrics['logistic_regression']['f1_score']}%")
    return metrics

if __name__ == "__main__":
    train_and_save_model()
