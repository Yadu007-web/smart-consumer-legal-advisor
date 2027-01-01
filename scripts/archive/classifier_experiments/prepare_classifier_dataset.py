import pandas as pd

INPUT_FILE = "data/processed/complaint_dataset_anonymized.csv"

OUTPUT_FILE = "data/processed/classifier_dataset_v1.csv"

MIN_SAMPLES = 13

SECTOR_NAMES = {
    101: "Banking",
    102: "Insurance",
    103: "Retail - Clothing",
    104: "Retail - Electronics",
    105: "Retail - Home and Furniture",
    106: "Retail - Groceries and FMCG",
    108: "E-commerce",
    109: "Telecommunications",
    110: "Consumer Electronics",
    111: "Healthcare and Pharmaceuticals",
    112: "Medical Services",
    113: "Transport - Airlines",
    114: "Transport - Railways",
    115: "Real Estate",
    116: "Utilities",
    117: "Automobiles",
    118: "Food Services",
    119: "Travel and Tourism",
    120: "Education",
    121: "Entertainment and Media",
    123: "Home Services",
    124: "Sports and Recreation",
    125: "Technology Services",
    999: "Others"
}


def main():

    df = pd.read_csv(INPUT_FILE)

    # Standardize sector names using sector codes.
    df["sector_label"] = df["sector_code"].map(SECTOR_NAMES)

    if df["sector_label"].isnull().any():
        raise ValueError("Some sector codes have no mapping.")

    # Identify eligible classes.
    counts = df["sector_code"].value_counts()

    eligible_codes = counts[
        counts >= MIN_SAMPLES
    ].index

    # Create experimental classifier dataset.
    classifier_df = df[
        df["sector_code"].isin(eligible_codes)
    ].copy()

    classifier_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== CLASSIFIER DATASET ==========")

    print("Original records:", len(df))
    print("Classifier records:", len(classifier_df))
    print("Excluded for initial experiment:",
          len(df) - len(classifier_df))

    print("Number of classes:",
          classifier_df["sector_code"].nunique())

    print("\n========== CLASS DISTRIBUTION ==========")

    print(
        classifier_df.groupby(
            ["sector_code", "sector_label"]
        ).size()
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()