import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# Paths
DATA_PATH = Path("data/processed/classifier_dataset_v1.csv")

MODEL_DIR = Path("models/sector_classifier")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    X = df["complaint_text"].astype(str)
    y = df["sector_code"]

    print("Total records:", len(df))
    print("Number of classes:", y.nunique())

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # TF-IDF configuration
    tfidf = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    # Models
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "linear_svm": LinearSVC(
            class_weight="balanced",
            random_state=42
        )
    }

    results = {}

    for model_name, classifier in models.items():

        print("\n" + "=" * 60)
        print("TRAINING:", model_name)
        print("=" * 60)

        pipeline = Pipeline([
            ("tfidf", tfidf),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        results[model_name] = {
            "pipeline": pipeline,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1
        }

        print("\nAccuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("Weighted F1:", round(weighted_f1, 4))

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        print("Confusion Matrix:")

        print(
            confusion_matrix(
                y_test,
                predictions,
                labels=sorted(y.unique())
            )
        )

    # Select model using macro F1
    best_name = max(
        results,
        key=lambda name: results[name]["macro_f1"]
    )

    best_pipeline = results[best_name]["pipeline"]

    # Save selected model
    joblib.dump(
        best_pipeline,
        MODEL_DIR / "best_sector_classifier.joblib"
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print("Selected model:", best_name)

    print(
        "Best Macro F1:",
        round(results[best_name]["macro_f1"], 4)
    )

    print("Model saved in:", MODEL_DIR)


if __name__ == "__main__":
    main()