import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consumer_protection_act_footnotes.json"
)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        footnotes = json.load(file)

    print("TOTAL FOOTNOTES:", len(footnotes))

    print("\nAVAILABLE FIELDS:")
    print(list(footnotes[0].keys()))

    for note in footnotes:
        print("\n" + "=" * 70)
        print(json.dumps(note, indent=2, ensure_ascii=False))

    print("\nFOOTNOTE INSPECTION COMPLETE")


if __name__ == "__main__":
    main()