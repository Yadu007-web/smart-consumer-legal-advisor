import json
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FILES = {
    "testset_v3": (
        PROJECT_ROOT
        / "data"
        / "knowledge_base"
        / "evaluation"
        / "generalqa"
        / "generalqa_retrieval_testset_v3.json"
    ),
    "labels_v3": (
        PROJECT_ROOT
        / "data"
        / "knowledge_base"
        / "evaluation"
        / "generalqa"
        / "generalqa_retrieval_relevance_labels_v3.csv"
    ),
    "rankings_v5": (
        PROJECT_ROOT
        / "data"
        / "knowledge_base"
        / "evaluation"
        / "generalqa"
        / "retrieval_v5"
        / "retrieval_rankings_v5.json"
    ),
}


def inspect_json(name, path):
    print("\n" + "=" * 75)
    print(f"{name.upper()} — JSON INSPECTION")
    print("=" * 75)

    if not path.exists():
        print(f"ERROR: File not found: {path}")
        return

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"File: {path}")
    print(f"Top-level type: {type(data).__name__}")

    if isinstance(data, dict):
        print(f"Top-level keys: {list(data.keys())}")

        for key, value in data.items():
            print(f"\nKEY: {key}")
            print(f"Type: {type(value).__name__}")

            if isinstance(value, list):
                print(f"Number of entries: {len(value)}")

                if value:
                    print("First entry:")
                    print(json.dumps(value[0], indent=2, ensure_ascii=False)[:5000])

            elif isinstance(value, dict):
                print("First-level keys:")
                print(list(value.keys())[:30])

                print("Sample:")
                print(json.dumps(value, indent=2, ensure_ascii=False)[:3000])

            else:
                print(f"Value: {str(value)[:500]}")

    elif isinstance(data, list):
        print(f"Number of entries: {len(data)}")

        if data:
            print("\nFirst entry:")
            print(json.dumps(data[0], indent=2, ensure_ascii=False)[:5000])


def inspect_csv(name, path):
    print("\n" + "=" * 75)
    print(f"{name.upper()} — CSV INSPECTION")
    print("=" * 75)

    if not path.exists():
        print(f"ERROR: File not found: {path}")
        return

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        print(f"File: {path}")
        print(f"Columns: {reader.fieldnames}")

        rows = list(reader)

    print(f"Number of records: {len(rows)}")

    for index, row in enumerate(rows[:3], start=1):
        print(f"\nRECORD {index}:")
        print(json.dumps(row, indent=2, ensure_ascii=False))


def main():
    print("=" * 75)
    print("GENERALQA HUMAN RELEVANCE REVIEW — INPUT INSPECTION")
    print("=" * 75)

    inspect_json("Testset V3", FILES["testset_v3"])
    inspect_csv("Relevance Labels V3", FILES["labels_v3"])
    inspect_json("Retrieval Rankings V5", FILES["rankings_v5"])

    print("\n" + "=" * 75)
    print("INSPECTION COMPLETE")
    print("=" * 75)


if __name__ == "__main__":
    main()