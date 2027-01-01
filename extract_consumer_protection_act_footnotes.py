import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consumer_protection_act_sections.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consumer_protection_act_footnotes.json"
)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        sections = json.load(file)

    section_2 = sections[1]["full_text"]
    section_55 = sections[54]["full_text"]

    footnotes = [
    {
        "footnote_id": "CPA_F001",
        "related_sections": [1],
        "scope": "Section-specific",
        "footnote_marker": "*",
        "footnote_text": (
            "Vide Notifn. No. S.O. 3912(E), dated 30th October, "
            "2019, this Act is made applicable to the Union territory "
            "of Jammu and Kashmir and the Union territory of Ladakh."
        ),
        "source_page": 6
    },
    {
        "footnote_id": "CPA_F002",
        "related_sections": [],
        "scope": "Act-wide commencement",
        "footnote_marker": "1",
        "footnote_text": (
            "20th July, 2020.—S. 2 [Except clauses (4), (13), (14), "
            "(16), (40)], s. 3 to 9 (both inclusive), s. 28 to 73 "
            "(both inclusive) [Except sub-clause (iv) of clause (a) "
            "of sub-section (1) of section 58], s. 74 to 81 "
            "(both inclusive), s. 82 to 87 (both inclusive), s. 90 "
            "and 91 [Except sections 88, 89, 92 and 93], s. 95, "
            "98,100 and 101 [Except clauses (f) to (m) and clauses "
            "(zg), (zh) and (zi) of sub-section 2], s. 102, 103, "
            "105, 106, 107 [Except sections 94, 96, 97, 99, 104], "
            "vide Notifn. No. S.O. 2351(E), dated 15th July, 2020, "
            "see Gazette of India, Extraordinary, Part II, sec. 3(ii)."
        ),
        "source_page": 6
    },
    {
        "footnote_id": "CPA_F003",
        "related_sections": [],
        "scope": "Act-wide commencement",
        "footnote_marker": "1 (continuation)",
        "footnote_text": (
            "24th July, 2020.—S. 2 [clauses (4), (13), (14), (16), "
            "(40)], s. 10 to 27 (both inclusive), sub-clause (iv) "
            "of clause (a) of sub-section (1) of section 58, s. 88, "
            "89, 92 and 93, 94, 96, 97 and 99, clause (f) to (m) "
            "of sub-section 2 and clauses (zg), (zh) and (zi) of "
            "sub-section 2 of s. 101, 104, vide Notifn. No. "
            "S.O. 2421(E), dated 23rd July 2020, see Gazette of "
            "India, Extraordinary, Part II, sec. 3(ii)."
        ),
        "source_page": 6
    },
    {
        "footnote_id": "CPA_F004",
        "related_sections": [55],
        "scope": "Section-specific amendment",
        "footnote_marker": "1",
        "footnote_text": (
            "Inserted by Act 33 of 2021, section 30 "
            "(effective 04-04-2021)."
        ),
        "source_page": 28
    },
    {
        "footnote_id": "CPA_F005",
        "related_sections": [55],
        "scope": "Section-specific amendment",
        "footnote_marker": "2",
        "footnote_text": (
            "Substituted by Act 17 of 2026, section 18 and "
            "Schedule II (effective 25-08-2026)."
        ),
        "source_page": 28
    }
]

    for note in footnotes:
        if not note["footnote_text"].strip():
            raise ValueError(
                f"Footnote text missing: {note['footnote_id']}"
            )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            footnotes,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("FOOTNOTE EXTRACTION COMPLETE")
    print("Total footnotes:", len(footnotes))

    for note in footnotes:
        print(
            note["footnote_id"],
            "|",
            note["scope"],
            "|",
            "Related sections:",
            note["related_sections"][:5],
            "..."
        )

    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
