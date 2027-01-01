import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


DATA_PATH = Path(
    "data/processed/classifier_dataset_v1.csv"
)

MODEL_DIR = Path("models/sector_classifier")

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    df = pd.read_csv(DATA_PATH)

    X = df["complaint_text"].astype(str)
    y = df["sector_code"]

    features = FeatureUnion([

        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=20000,
            min_df=2,
            sublinear_tf=True,
            stop_words="english"
        )),

        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=15000,
            min_df=2,
            sublinear_tf=True
        ))

    ])

    model = Pipeline([

        ("features", features),

        ("classifier", LinearSVC(
            C=5,
            class_weight="balanced",
            random_state=42
        ))

    ])

    print("Training final development model...")

    model.fit(X, y)

    model_path = (
        MODEL_DIR / "sector_classifier_v2.joblib"
    )

    joblib.dump(model, model_path)

    print("\n========== MODEL SAVED ==========")

    print("Training records:", len(X))
    print("Classes:", y.nunique())
    print("Algorithm: Linear SVM")
    print("C: 5")
    print("Features: Word + Character TF-IDF")
    print("Model path:", model_path)


if __name__ == "__main__":
    main()