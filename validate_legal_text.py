import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consumer_protection_act_sections_cleaned.json"
)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        sections = json.load(file)

    texts = [
        section["full_text"].strip()
        for section in sections
    ]

    counts = Counter(texts)

    duplicate_groups = {
        text: count
        for text, count in counts.items()
        if count > 1
    }

    print("Total sections:", len(sections))

    print(
        "Duplicate text groups:",
        len(duplicate_groups)
    )

    if duplicate_groups:
        print("\nDuplicate sections:")

        for text in duplicate_groups:
            numbers = [
                section["section_number"]
                for section in sections
                if section["full_text"].strip() == text
            ]

            print(numbers)

    print("\nSections with fewer than 200 characters:")

    short_sections = [
        section
        for section in sections
        if len(section["full_text"].strip()) < 200
    ]

    if not short_sections:
        print("None")

    for section in short_sections:
        print(
            f"Section {section['section_number']}: "
            f"{len(section['full_text'])} characters | "
            f"{section['section_title']}"
        )

    print("\nText quality check complete")


if __name__ == "__main__":
    main()