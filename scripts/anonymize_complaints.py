import re
import pandas as pd

from pathlib import Path
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_anonymizer import AnonymizerEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "complaint_dataset_raw.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "complaint_dataset_anonymized.csv"
)


def create_analyzer():

    analyzer = AnalyzerEngine()

    # Indian mobile number recognizer
    mobile_pattern = Pattern(
        name="indian_mobile",
        regex=r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)",
        score=0.85
    )

    mobile_recognizer = PatternRecognizer(
        supported_entity="PHONE_NUMBER",
        patterns=[mobile_pattern]
    )

    analyzer.registry.add_recognizer(mobile_recognizer)

    # Indian PIN code recognizer
    pin_pattern = Pattern(
        name="indian_pin",
        regex=r"(?<!\d)[1-9]\d{5}(?!\d)",
        score=0.85
    )

    pin_recognizer = PatternRecognizer(
        supported_entity="IN_PIN_CODE",
        patterns=[pin_pattern]
    )

    analyzer.registry.add_recognizer(pin_recognizer)

    return analyzer


def anonymize_text(text, analyzer, anonymizer):

    if not isinstance(text, str):
        return ""

    results = analyzer.analyze(
        text=text,
        language="en"
    )

    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=results
    )

    # Additional email protection
    cleaned = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL]",
        anonymized.text
    )

    return cleaned


def main():

    print("Loading raw complaint dataset...")

    df = pd.read_csv(INPUT_FILE)

    analyzer = create_analyzer()
    anonymizer = AnonymizerEngine()

    print("Starting anonymization...")

    df["complaint_text"] = df["complaint_text"].fillna("").apply(
        lambda text: anonymize_text(
            text,
            analyzer,
            anonymizer
        )
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== ANONYMIZATION SUMMARY ==========")

    print("Total records:", len(df))
    print("Output:", OUTPUT_FILE)

    print(
        "Empty text records:",
        (df["complaint_text"].str.strip() == "").sum()
    )


if __name__ == "__main__":
    main()