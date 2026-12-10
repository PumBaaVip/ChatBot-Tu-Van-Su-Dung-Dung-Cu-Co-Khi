"""Huấn luyện mô hình ML phân loại ý định (TF-IDF + LogisticRegression) và lưu models/intent_pipeline.joblib."""

from __future__ import annotations

import joblib
from sklearn.model_selection import train_test_split

from chatbot.config import DATA_DIR, INTENT_MODEL_PATH
from training.dataset import load_dataset
from training.evaluate import print_evaluation
from training.pipeline import build_pipeline


def main() -> dict:
    questions, labels = load_dataset(DATA_DIR / "intents.csv")
    train_text, test_text, train_labels, test_labels = train_test_split(
        questions, labels, stratify=labels, test_size=0.25, random_state=42
    )

    eval_model = build_pipeline()
    eval_model.fit(train_text, train_labels)
    metrics = print_evaluation(test_labels, eval_model.predict(test_text))

    deployed_model = build_pipeline()
    deployed_model.fit(questions, labels)
    INTENT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(deployed_model, INTENT_MODEL_PATH)
    print(f"Saved pipeline: {INTENT_MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    main()
