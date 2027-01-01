import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


DATA_PATH = "data/processed/classifier_dataset_v1.csv"


def main():

    df = pd.read_csv(DATA_PATH)

    X = df["complaint_text"].astype(str)
    y = df["sector_code"]

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=42
        )
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "weighted_f1": "f1_weighted"
    }

    print("DATASET:", len(df))
    print("CLASSES:", y.nunique())
    print("CROSS-VALIDATION: 5 FOLDS")

    for name, classifier in models.items():

        pipeline = Pipeline([

            ("tfidf", TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=20000,
                min_df=2,
                max_df=0.95,
                sublinear_tf=True
            )),

            ("classifier", classifier)

        ])

        results = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        print("\n" + "=" * 55)
        print(name)
        print("=" * 55)

        for metric in scoring:

            scores = results[f"test_{metric}"]

            print(
                f"{metric}: "
                f"{scores.mean():.4f} "
                f"+/- {scores.std():.4f}"
            )


if __name__ == "__main__":
    main()