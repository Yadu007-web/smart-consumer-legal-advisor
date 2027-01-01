import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "consumer_protection_act_sections.json"
)

FOOTNOTES_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "consumer_protection_act_footnotes.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "consumer_protection_act_sections_cleaned.json"
)


def clean_section_text(section):
    text = section["full_text"]

    # Remove territorial and commencement footnotes
    # accidentally included in Section 2.
    if section["section_number"] == 2:
        start_marker = (
            "*. Vide Notifn. No. S.O. 3912(E)"
        )

        end_marker = (
            "(4) “Central Authority”"
        )

        start = text.find(start_marker)
        end = text.find(end_marker)

        if start == -1 or end == -1 or start >= end:
            raise ValueError(
                "Could not safely locate Section 2 footnotes."
            )

        text = text[:start] + text[end:]

    # Remove amendment notes incorrectly included
    # in Section 58.
    if section["section_number"] == 58:
        start_marker = (
            "1. Ins. by Act 33 of 2021"
        )

        end_marker = (
            "(b) to call for the records"
        )

        start = text.find(start_marker)
        end = text.find(end_marker)

        if start == -1 or end == -1 or start >= end:
            raise ValueError(
                "Could not safely locate Section 58 footnotes."
            )

        text = text[:start] + text[end:]

    return text.strip()


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        sections = json.load(file)

    with open(FOOTNOTES_FILE, "r", encoding="utf-8") as file:
        footnotes = json.load(file)

    # Attach only section-specific footnotes.
    footnotes_by_section = {}

    for note in footnotes:
        if note["scope"] in ["Section-specific","Section-specific amendment"]:
            for number in note["related_sections"]:
                footnotes_by_section.setdefault(
                    number, []
                ).append(note["footnote_id"])

    cleaned_sections = []

    for section in sections:
        cleaned = section.copy()

        cleaned["full_text"] = clean_section_text(section)

        cleaned["footnote_ids"] = footnotes_by_section.get(
            section["section_number"], []
        )

        cleaned_sections.append(cleaned)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            cleaned_sections,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("CLEANING COMPLETE")
    print("Total sections:", len(cleaned_sections))

    for number in [1, 2, 55, 58]:
        section = cleaned_sections[number - 1]

        print(
            f"Section {number}: "
            f"{len(section['full_text'])} characters"
        )

        print("Footnotes:", section["footnote_ids"])

    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":
    main()