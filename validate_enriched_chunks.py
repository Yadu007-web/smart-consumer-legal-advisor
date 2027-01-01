import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CHUNK_FILE = (
    ROOT / "data" / "knowledge_base"
    / "chunks" / "consumer_protection_act_chunks_enriched.json"
)

ACT_WIDE_FILE = (
    ROOT / "data" / "knowledge_base"
    / "chunks" / "consumer_protection_act_act_wide_notes.json"
)

FOOTNOTE_FILE = (
    ROOT / "data" / "processed"
    / "consumer_protection_act_footnotes.json"
)


def main():
    with open(CHUNK_FILE, encoding="utf-8") as f:
        chunks = json.load(f)

    with open(ACT_WIDE_FILE, encoding="utf-8") as f:
        act_wide = json.load(f)

    with open(FOOTNOTE_FILE, encoding="utf-8") as f:
        original = json.load(f)

    attached_ids = [
        note["footnote_id"]
        for chunk in chunks
        for note in chunk["footnotes"]
    ]

    act_wide_ids = [
        note["footnote_id"]
        for note in act_wide
    ]

    original_ids = [
        note["footnote_id"]
        for note in original
    ]

    print("Total enriched chunks:", len(chunks))
    print("Attached footnotes:", attached_ids)
    print("Act-wide footnotes:", act_wide_ids)

    print(
        "All footnotes accounted for:",
        sorted(attached_ids + act_wide_ids)
        == sorted(original_ids)
    )

    print(
        "Duplicate attached IDs:",
        len(attached_ids) != len(set(attached_ids))
    )

    print(
        "Incorrect Section 55 links:",
        [
            note["footnote_id"]
            for note in chunks[54]["footnotes"]
            if 55 not in note["related_sections"]
        ]
    )

    print(
        "Incorrect Section 1 links:",
        [
            note["footnote_id"]
            for note in chunks[0]["footnotes"]
            if 1 not in note["related_sections"]
        ]
    )

    print("\nFOOTNOTE VALIDATION COMPLETE")


if __name__ == "__main__":
    main()