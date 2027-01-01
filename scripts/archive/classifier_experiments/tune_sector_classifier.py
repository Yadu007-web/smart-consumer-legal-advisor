import pandas as pd

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


df = pd.read_csv(
    "data/processed/classifier_dataset_v1.csv"
)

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


pipeline = Pipeline([

    ("features", features),

    ("classifier", LinearSVC(
        class_weight="balanced",
        random_state=42
    ))

])


parameters = {
    "classifier__C": [0.1, 0.5, 1, 2, 5]
}


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


search = GridSearchCV(
    pipeline,
    parameters,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)


print("Starting hyperparameter tuning...")

search.fit(X, y)


print("\n========== TUNING RESULTS ==========")

print("Best parameters:")
print(search.best_params_)

print("\nBest cross-validation Macro F1:")
print(round(search.best_score_, 4))

print("\nAll results:")

for mean, std, params in zip(
    search.cv_results_["mean_test_score"],
    search.cv_results_["std_test_score"],
    search.cv_results_["params"]
):

    print(
        params,
        "Macro F1:",
        round(mean, 4),
        "+/-",
        round(std, 4)
    )


print("\nTuning complete.")