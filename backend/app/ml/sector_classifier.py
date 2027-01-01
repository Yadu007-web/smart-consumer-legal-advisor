from pathlib import Path
import joblib


# Find project root independently of the terminal's current directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "sector_classifier"
    / "sector_classifier_v2.joblib"
)

SECTOR_NAMES = {
    101: "Banking",
    102: "Insurance",
    103: "Telecommunications",
    104: "Retail - Electronics",
    105: "Retail",
    106: "Healthcare",
    108: "E-commerce",
    109: "Education",
    110: "Consumer Electronics",
    111: "Food and Beverages",
    112: "Transportation",
    113: "Energy",
    114: "Government Services",
    115: "Real Estate",
    116: "Utilities",
    117: "Automobiles",
    118: "Hospitality",
    119: "Travel and Tourism",
    120: "Entertainment",
    121: "Personal Care",
    123: "Other Services",
    124: "Agriculture",
    125: "Manufacturing",
    999: "Others",
}


_model = None


def load_model():
    """Load the trained classifier once and reuse it."""

    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Sector classifier not found: {MODEL_PATH}"
            )

        _model = joblib.load(MODEL_PATH)

    return _model


def predict_sector(complaint_text: str):
    """Predict the consumer complaint sector."""

    if not isinstance(complaint_text, str):
        raise ValueError("Complaint text must be a string.")

    complaint_text = complaint_text.strip()

    if len(complaint_text) < 20:
        raise ValueError(
            "Complaint text must contain at least 20 characters."
        )

    model = load_model()

    predicted_code = int(model.predict([complaint_text])[0])

    # LinearSVC decision scores are ranking scores, not probabilities.
    decision_scores = model.decision_function([complaint_text])[0]

    ranked_indices = decision_scores.argsort()[::-1][:3]

    top_predictions = []

    for index in ranked_indices:
        code = int(model.classes_[index])

        top_predictions.append({
            "sector_code": code,
            "sector_name": SECTOR_NAMES.get(code, "Unknown"),
            "decision_score": round(float(decision_scores[index]), 4)
        })

    return {
        "sector_code": predicted_code,
        "sector_name": SECTOR_NAMES.get(
            predicted_code, "Unknown"
        ),
        "top_predictions": top_predictions
    }