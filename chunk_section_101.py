import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_38_integrated.json"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_act_section_101_chunks.json"
)

EXPECTED_CLAUSES = (
    list("abcdefghijklmnopqrstuvwxyz")
    + ["z" + letter for letter in "abcdefghij"]
)

GROUPS = [
    [],
    ["a", "b", "c", "d", "e", "f"],
    ["g", "h", "i"],
    ["j", "k", "l", "m"],
    ["n", "o", "p", "q"],
    ["r", "s", "t"],
    ["u", "v", "w", "x"],
    ["y", "z", "za", "zb", "zc"],
    ["zd", "ze", "zf"],
    ["zg", "zh", "zi", "zj"],
]


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_clauses(text):

    matches = list(
        re.finditer(
            r"(?m)^\s*\(([a-z]{1,2})\)",
            text
        )
    )

    clauses = {}

    for index, match in enumerate(matches):

        start = match.start()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        label = match.group(1)

        clauses[label] = text[start:end].strip()

    return clauses


def main():

    master = load_json(INPUT_FILE)

    matches = [
        chunk for chunk in master
        if chunk["chunk_id"] == "CPA_2019_S101"
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one Section 101 chunk, found {len(matches)}"
        )

    original = matches[0]
    text = original["text"]

    subsection_2_match = re.search(
        r"(?m)^\s*\(2\)(?=\s)",
        text
    )

    if not subsection_2_match:
        raise ValueError("Could not locate subsection (2).")

    subsection_1_text = text[:subsection_2_match.start()].strip()

    subsection_2_text = text[
        subsection_2_match.start():
    ].strip()

    clauses = extract_clauses(subsection_2_text)

    if list(clauses.keys()) != EXPECTED_CLAUSES:
        raise ValueError("Clause sequence mismatch.")

    generated = []

    # Chunk 1: Subsection (1)
    generated.append({
        **original,
        "chunk_id": "CPA_2019_S101_SUB01_C01",
        "chunk_type": "legal_subsection",
        "subsection_number": 1,
        "subsection_chunk_number": 1,
        "text": subsection_1_text,
    })

    # Remaining chunks: grouped clauses
    for chunk_number, group in enumerate(GROUPS[1:], start=2):

        group_text = "\n".join(
            clauses[label]
            for label in group
        )

        generated.append({
            **original,
            "chunk_id": (
                f"CPA_2019_S101_SUB02_C{chunk_number:02d}"
            ),
            "chunk_type": "legal_subsection",
            "subsection_number": 2,
            "subsection_chunk_number": chunk_number,
            "text": (
                "(2) Without prejudice to the generality of "
                "the foregoing power, such rules may provide for,—\n"
                + group_text
            ),
        })

    ids = [chunk["chunk_id"] for chunk in generated]

    if len(generated) != 10:
        raise ValueError("Expected exactly 10 chunks.")

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            generated,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("SECTION 101 CHUNK GENERATION COMPLETE")
    print("=" * 60)

    print("Original words:", len(text.split()))
    print("Generated chunks:", len(generated))

    print("\nCHUNK DETAILS")
    print("-" * 60)

    for chunk in generated:
        print(
            f"{chunk['chunk_id']} | "
            f"{len(chunk['text'].split())} words"
        )

    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":
    main()