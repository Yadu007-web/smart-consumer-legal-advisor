import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consumer_protection_act_sections_cleaned.json"
)

TARGET_SECTIONS = [5, 7, 9, 54, 61, 97, 100]


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        sections = json.load(file)

    for section in sections:
        if section["section_number"] in TARGET_SECTIONS:
            print("\n" + "=" * 70)
            print(
                f"SECTION {section['section_number']}: "
                f"{section['section_title']}"
            )
            print("=" * 70)
            print(section["full_text"])
            print("\nPages:", section["start_page"], "-", section["end_page"])


if __name__ == "__main__":
    main()