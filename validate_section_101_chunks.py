import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

SOURCE_FILE = CHUNKS_DIR / "all_legal_chunks_section_38_integrated.json"

CHUNK_FILE = (
    CHUNKS_DIR
    / "consumer_protection_act_section_101_chunks.json"
)

EXPECTED_CLAUSES = (
    list("abcdefghijklmnopqrstuvwxyz")
    + ["z" + letter for letter in "abcdefghij"]
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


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

        clauses[match.group(1)] = text[start:end].strip()

    return clauses


def main():

    source = load_json(SOURCE_FILE)
    generated = load_json(CHUNK_FILE)

    original_matches = [
        chunk for chunk in source
        if chunk["chunk_id"] == "CPA_2019_S101"
    ]

    if len(original_matches) != 1:
        raise ValueError("Expected exactly one original Section 101.")

    original = original_matches[0]

    # Verify subsection (1).
    subsection_2_match = re.search(
        r"(?m)^\s*\(2\)(?=\s)",
        original["text"]
    )

    if not subsection_2_match:
        raise ValueError("Subsection (2) not found.")

    original_subsection_1 = normalize(
        original["text"][:subsection_2_match.start()]
    )

    generated_subsection_1 = normalize(
        generated[0]["text"]
    )

    subsection_1_correct = (
        original_subsection_1 == generated_subsection_1
    )

    # Extract original clauses.
    original_clauses = extract_clauses(
        original["text"][subsection_2_match.start():]
    )

    # Extract all generated clauses.
    generated_clauses = {}

    for chunk in generated:

        chunk_clauses = extract_clauses(chunk["text"])

        for label, clause_text in chunk_clauses.items():

            if label in generated_clauses:
                raise ValueError(
                    f"Duplicate clause detected: ({label})"
                )

            generated_clauses[label] = clause_text

    # Verify clause sequence.
    sequence_correct = (
        list(original_clauses.keys()) == EXPECTED_CLAUSES
        and list(generated_clauses.keys()) == EXPECTED_CLAUSES
    )

    # Compare each complete clause.
    mismatches = []

    for label in EXPECTED_CLAUSES:

        if normalize(original_clauses[label]) != normalize(
            generated_clauses[label]
        ):
            mismatches.append(label)

    text_correct = len(mismatches) == 0

    # Check chunk IDs.
    ids = [chunk["chunk_id"] for chunk in generated]

    unique_ids = len(ids) == len(set(ids))

    # Check chunk metadata.
    metadata_correct = all(
        chunk.get("section_number") == 101
        and chunk.get("subsection_number") in {1, 2}
        and chunk.get("text", "").strip()
        for chunk in generated
    )

    print("SECTION 101 CHUNK VALIDATION")
    print("=" * 60)

    print("Original words:", len(original["text"].split()))
    print("Generated chunks:", len(generated))
    print("Original clauses:", len(original_clauses))
    print("Generated clauses:", len(generated_clauses))

    print("\nVALIDATION RESULTS")
    print("-" * 60)

    print("Subsection (1) preserved:", subsection_1_correct)
    print("All 36 clauses preserved:", text_correct)
    print("Clause sequence correct:", sequence_correct)
    print("Unique chunk IDs:", unique_ids)
    print("Metadata and non-empty text correct:", metadata_correct)

    if mismatches:
        print("Mismatched clauses:", mismatches)

    passed = (
        len(generated) == 10
        and subsection_1_correct
        and text_correct
        and sequence_correct
        and unique_ids
        and metadata_correct
    )

    print("\nVALIDATION RESULT")

    if passed:
        print("SECTION 101 CHUNK VALIDATION PASSED")
    else:
        print("SECTION 101 CHUNK VALIDATION FAILED")


if __name__ == "__main__":
    main()