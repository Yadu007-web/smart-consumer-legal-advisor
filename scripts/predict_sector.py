import joblib

from pathlib import Path


MODEL_PATH = Path(
    "models/sector_classifier/sector_classifier_v2.joblib"
)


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


def predict_sector(model, complaint):

    prediction = int(model.predict([complaint])[0])

    scores = model.decision_function([complaint])[0]

    classes = model.classes_

    ranked = sorted(
        zip(classes, scores),
        key=lambda item: item[1],
        reverse=True
    )

    print("\n========== PREDICTION ==========")

    print("Predicted sector code:", prediction)

    print(
        "Predicted sector:",
        SECTOR_NAMES.get(prediction, "Unknown")
    )

    print("\nTop 3 model decision scores:")

    for code, score in ranked[:3]:

        print(
            SECTOR_NAMES.get(int(code), "Unknown"),
            "| Code:", int(code),
            "| Score:", round(float(score), 4)
        )

    print(
        "\nNote: Decision scores are not probabilities "
        "or calibrated confidence percentages."
    )


def main():

    print("Loading sector classifier...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    print("\nEnter a consumer complaint.")
    complaint = input("\nComplaint: ").strip()

    if len(complaint) < 20:

        print("Please enter a longer complaint.")
        return

    predict_sector(model, complaint)


if __name__ == "__main__":
    main()