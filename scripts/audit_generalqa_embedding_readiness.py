
import json
import re
import html
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNK_FILE = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_chunks_candidate_v2.json"
)

AUDIT_FILE = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_embedding_readiness_audit_v2.json"
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_CHUNKS = 56

EXPECTED_NEW_IDS = {
    "GENERAL_054",
    "GENERAL_055",
    "GENERAL_056",
}

SHORT_TOKEN_WARNING = 20
LONG_TOKEN_WARNING = 450
VERY_LONG_TOKEN_WARNING = 512


def normalize(text):
    return " ".join(str(text).lower().split())


def percentile(values, p):
    if not values:
        return None

    index = round((len(values) - 1) * p)
    return values[index]


def main():

    print("=" * 68)
    print("GENERALQA EMBEDDING READINESS AUDIT V2")
    print("=" * 68)

    if not CHUNK_FILE.exists():
        raise FileNotFoundError(CHUNK_FILE)

    with CHUNK_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = data["chunks"]

    if data.get("version") != "candidate_v2":
        raise ValueError("Incorrect candidate version.")

    if len(chunks) != EXPECTED_CHUNKS:
        raise ValueError(
            f"Expected {EXPECTED_CHUNKS} chunks, found {len(chunks)}."
        )

    print(f"\nChunks loaded: {len(chunks)}")
    print("Candidate version: PASS")

    # ------------------------------------------------------
    # 1. Load tokenizer
    # ------------------------------------------------------

    print("\n[1/7] Loading embedding tokenizer...")

    tokenizer = None
    tokenizer_error = None

    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            EMBEDDING_MODEL
        )

        print("Tokenizer loaded:", EMBEDDING_MODEL)

    except Exception as exc:
        tokenizer_error = str(exc)

        print("TOKENIZER UNAVAILABLE")
        print("Reason:", tokenizer_error[:300])

    # ------------------------------------------------------
    # 2. Text integrity
    # ------------------------------------------------------

    print("\n[2/7] Checking text integrity...")

    empty_chunks = []
    short_chunks = []
    broken_unicode = []
    html_remnants = []
    missing_separators = []
    replacement_characters = []
    malformed_html_entities = []

    token_lengths = []
    character_lengths = []

    for chunk in chunks:

        text = chunk.get("text", "")
        chunk_id = chunk.get("id", "UNKNOWN")

        if not isinstance(text, str):
            empty_chunks.append(chunk_id)
            continue

        if not text.strip():
            empty_chunks.append(chunk_id)

        if len(text.strip()) < 100:
            short_chunks.append(chunk_id)

        if "\ufffd" in text:
            replacement_characters.append(chunk_id)

        if re.search(r"<[^>]+>", text):
            html_remnants.append(chunk_id)

        if "\n\nAnswer: " not in text:
            missing_separators.append(chunk_id)

        if any(
            ord(char) < 32 and char not in "\n\t\r"
            for char in text
        ):
            broken_unicode.append(chunk_id)

        if re.search(r"&(?:amp|lt|gt|quot|nbsp);", text):
            malformed_html_entities.append(chunk_id)

        character_lengths.append(len(text))

        if tokenizer:

            token_count = len(
                tokenizer.encode(
                    text,
                    add_special_tokens=True,
                    truncation=False
                )
            )

            token_lengths.append(token_count)

    print("Empty chunks:", len(empty_chunks))
    print("Short chunks (<100 characters):", len(short_chunks))
    print("HTML remnants:", len(html_remnants))
    print("HTML entity remnants:", len(malformed_html_entities))
    print("Missing separators:", len(missing_separators))
    print("Replacement characters:", len(replacement_characters))
    print("Control-character issues:", len(broken_unicode))

    # ------------------------------------------------------
    # 3. Duplicate content
    # ------------------------------------------------------

    print("\n[3/7] Checking duplicate content...")

    normalized_texts = [
        normalize(chunk["text"])
        for chunk in chunks
    ]

    text_counts = Counter(normalized_texts)

    duplicate_texts = {
        text: count
        for text, count in text_counts.items()
        if count > 1
    }

    normalized_questions = [
        normalize(chunk["metadata"]["question"])
        for chunk in chunks
    ]

    question_counts = Counter(normalized_questions)

    duplicate_questions = {
        question: count
        for question, count in question_counts.items()
        if count > 1
    }

    normalized_qa_pairs = [
        normalize(chunk["metadata"]["question"])
        + " "
        + normalize(
            chunk["text"].split("\n\nAnswer: ", 1)[-1]
        )
        for chunk in chunks
    ]

    qa_counts = Counter(normalized_qa_pairs)

    duplicate_qa_pairs = {
        pair: count
        for pair, count in qa_counts.items()
        if count > 1
    }

    print("Duplicate complete chunks:", len(duplicate_texts))
    print("Duplicate questions:", len(duplicate_questions))
    print("Duplicate QA pairs:", len(duplicate_qa_pairs))

    # ------------------------------------------------------
    # 4. Character length distribution
    # ------------------------------------------------------

    print("\n[4/7] Character length distribution...")

    sorted_characters = sorted(character_lengths)

    char_stats = {
        "minimum": min(character_lengths),
        "median": percentile(sorted_characters, 0.50),
        "p90": percentile(sorted_characters, 0.90),
        "maximum": max(character_lengths),
        "average": round(
            sum(character_lengths) / len(character_lengths), 2
        ),
    }

    print(char_stats)

    # ------------------------------------------------------
    # 5. Token length distribution
    # ------------------------------------------------------

    print("\n[5/7] Token length distribution...")

    token_stats = None

    short_token_chunks = []
    long_token_chunks = []
    very_long_token_chunks = []

    if tokenizer:

        for chunk, count in zip(chunks, token_lengths):

            if count < SHORT_TOKEN_WARNING:
                short_token_chunks.append(chunk["id"])

            if count > LONG_TOKEN_WARNING:
                long_token_chunks.append({
                    "id": chunk["id"],
                    "tokens": count
                })

            if count > VERY_LONG_TOKEN_WARNING:
                very_long_token_chunks.append({
                    "id": chunk["id"],
                    "tokens": count
                })

        sorted_tokens = sorted(token_lengths)

        token_stats = {
            "minimum": min(token_lengths),
            "median": percentile(sorted_tokens, 0.50),
            "p90": percentile(sorted_tokens, 0.90),
            "maximum": max(token_lengths),
            "average": round(
                sum(token_lengths) / len(token_lengths), 2
            ),
        }

        print("Token statistics:", token_stats)
        print("Chunks below 20 tokens:", len(short_token_chunks))
        print("Chunks above 450 tokens:", len(long_token_chunks))
        print("Chunks above 512 tokens:", len(very_long_token_chunks))

    else:

        print("Token statistics: NOT AVAILABLE")
        print("Install transformers and retry for exact counts.")

    # ------------------------------------------------------
    # 6. Inspect suspicious content
    # ------------------------------------------------------

    print("\n[6/7] Suspicious content summary...")

    print("Empty chunks:", empty_chunks)
    print("HTML remnants:", html_remnants)
    print("HTML entity remnants:", malformed_html_entities)
    print("Replacement characters:", replacement_characters)
    print("Missing separators:", missing_separators)

    if very_long_token_chunks:

        print("\nVery long chunks:")

        for item in very_long_token_chunks:
            print(item)

    # ------------------------------------------------------
    # 7. Save report
    # ------------------------------------------------------

    print("\n[7/7] Saving audit report...")

    source_ids = {
        chunk["metadata"]["source_entry_id"]
        for chunk in chunks
    }

    new_ids_present = EXPECTED_NEW_IDS.issubset(source_ids)

    # Structural integrity is distinct from tokenizer availability.
    structural_pass = not any([
        empty_chunks,
        html_remnants,
        malformed_html_entities,
        missing_separators,
        replacement_characters,
        broken_unicode,
        duplicate_texts,
        duplicate_questions,
        duplicate_qa_pairs,
    ])

    audit = {
        "test": "GeneralQA Technical Test 3 - Candidate V2",
        "candidate_version": data.get("version"),
        "embedding_model": EMBEDDING_MODEL,
        "chunk_count": len(chunks),
        "new_sector_ids_present": new_ids_present,
        "character_statistics": char_stats,
        "tokenizer_available": tokenizer is not None,
        "tokenizer_error": tokenizer_error,
        "token_statistics": token_stats,
        "warnings": {
            "short_character_chunks": short_chunks,
            "short_token_chunks": short_token_chunks,
            "long_token_chunks": long_token_chunks,
            "very_long_token_chunks": very_long_token_chunks,
        },
        "integrity_checks": {
            "empty_chunks": empty_chunks,
            "html_remnants": html_remnants,
            "html_entity_remnants": malformed_html_entities,
            "missing_separators": missing_separators,
            "replacement_characters": replacement_characters,
            "control_character_issues": broken_unicode,
            "duplicate_complete_chunks": len(duplicate_texts),
            "duplicate_questions": len(duplicate_questions),
            "duplicate_qa_pairs": len(duplicate_qa_pairs),
        },
        "structural_result": (
            "PASS" if structural_pass and new_ids_present
            else "REVIEW_REQUIRED"
        ),
        "embedding_generation": "NOT_STARTED",
        "master_kb_integration": "NOT_STARTED",
    }

    with AUDIT_FILE.open("w", encoding="utf-8") as f:

        json.dump(
            audit,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 68)
    print("TECHNICAL TEST 3 AUDIT COMPLETE")
    print("=" * 68)

    print("Structural result:", audit["structural_result"])
    print("Tokenizer available:", tokenizer is not None)
    print("New sector entries:", "PASS" if new_ids_present else "FAIL")
    print("Audit saved:", AUDIT_FILE)

    print("\nEmbedding generation: NOT STARTED")
    print("Master KB integration: NOT STARTED")


if __name__ == "__main__":
    main()
