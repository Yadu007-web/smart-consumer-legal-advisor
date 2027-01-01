import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

CHUNK_FILE = (
    PROJECT_ROOT / "data" / "knowledge_base"
    / "chunks" / "consumer_protection_act_chunks.json"
)

FOOTNOTE_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "consumer_protection_act_footnotes.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "knowledge_base"
    / "chunks" / "consumer_protection_act_chunks_enriched.json"
)

ACT_WIDE_FILE = (
    PROJECT_ROOT / "data" / "knowledge_base"
    / "chunks" / "consumer_protection_act_act_wide_notes.json"
)


def main():
    with open(CHUNK_FILE, encoding="utf-8") as file:
        chunks = json.load(file)

    with open(FOOTNOTE_FILE, encoding="utf-8") as file:
        footnotes = json.load(file)

    section_notes = {}
    act_wide_notes = []

    for note in footnotes:
        if note["scope"] == "Act-wide commencement":
            act_wide_notes.append(note)

        else:
            for section_number in note["related_sections"]:
                section_notes.setdefault(
                    section_number, []
                ).append(note)

    for chunk in chunks:
        chunk["footnotes"] = section_notes.get(
            chunk["section_number"], []
        )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks, file,
            indent=2,
            ensure_ascii=False
        )

    with open(ACT_WIDE_FILE, "w", encoding="utf-8") as file:
        json.dump(
            act_wide_notes, file,
            indent=2,
            ensure_ascii=False
        )

    print("FOOTNOTE ENRICHMENT COMPLETE")
    print("Enriched chunks:", len(chunks))
    print("Act-wide notes:", len(act_wide_notes))

    for number in [1, 55]:
        chunk = chunks[number - 1]

        print(
            f"\nSection {number} footnotes:",
            [n["footnote_id"] for n in chunk["footnotes"]]
        )

    print("\nOutput:", OUTPUT_FILE)
    print("Act-wide notes:", ACT_WIDE_FILE)


if __name__ == "__main__":
    main()