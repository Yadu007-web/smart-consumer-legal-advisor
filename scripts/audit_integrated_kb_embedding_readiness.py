
import json
import re
from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_v1.json"
)

OUTPUT_DIR = (
    ROOT / "data/knowledge_base/chunks/integrated"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "integrated_kb_embedding_readiness_audit_v1.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 512


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    print("=" * 75)
    print("INTEGRATED KB EMBEDDING READINESS AUDIT V1")
    print("=" * 75)

    chunks = load_json(INPUT_FILE)

    print("\n[1] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Model:", MODEL_NAME)
    print("Maximum token limit:", MAX_TOKENS)

    print("\n[2] Inspecting chunks...")

    token_lengths = []
    chunk_reports = []

    empty_chunks = []
    short_chunks = []
    over_limit_chunks = []
    invalid_unicode_chunks = []
    control_character_chunks = []
    html_chunks = []
    missing_metadata_chunks = []
    serialization_errors = []
    missing_source_chunks = []
    missing_id_chunks = []

    for index, chunk in enumerate(chunks):

        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text")

        if not chunk_id:
            missing_id_chunks.append(index)

        if not isinstance(text, str) or not text.strip():
            empty_chunks.append(chunk_id or index)
            continue

        encoded = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )

        token_count = len(encoded["input_ids"])
        token_lengths.append(token_count)

        if token_count < 20:
            short_chunks.append({
                "chunk_id": chunk_id,
                "token_count": token_count
            })

        if token_count > MAX_TOKENS:
            over_limit_chunks.append({
                "chunk_id": chunk_id,
                "token_count": token_count,
                "excess_tokens": token_count - MAX_TOKENS
            })

        if "\ufffd" in text:
            invalid_unicode_chunks.append(chunk_id)

        if "\x00" in text:
            control_character_chunks.append(chunk_id)

        suspicious_controls = [
            char for char in text
            if ord(char) < 32 and char not in "\n\r\t"
        ]

        if suspicious_controls:
            control_character_chunks.append(chunk_id)

        if re.search(
            r"<\s*(html|body|div|span|p|table|br|script)\b",
            text,
            flags=re.IGNORECASE
        ):
            html_chunks.append(chunk_id)

        metadata = chunk.get("generalqa_metadata")

        if chunk.get("chunk_type") == "general_qa":

            if not isinstance(metadata, dict):
                missing_metadata_chunks.append(chunk_id)

            else:
                if not metadata.get("source_entry_id"):
                    missing_source_chunks.append(chunk_id)

        try:
            json.dumps(chunk, ensure_ascii=False)

        except (TypeError, ValueError) as error:
            serialization_errors.append({
                "chunk_id": chunk_id,
                "error": str(error)
            })

        chunk_reports.append({
            "chunk_id": chunk_id,
            "chunk_type": chunk.get("chunk_type"),
            "token_count": token_count,
            "character_count": len(text),
            "within_model_limit": token_count <= MAX_TOKENS
        })

    print("\n[3] Token statistics")

    if token_lengths:
        sorted_lengths = sorted(token_lengths)

        def percentile(values, p):
            position = round((len(values) - 1) * p)
            return values[position]

        print("Chunks tokenized:", len(token_lengths))
        print("Minimum:", min(token_lengths))
        print("Median:", percentile(sorted_lengths, 0.50))
        print("90th percentile:", percentile(sorted_lengths, 0.90))
        print("95th percentile:", percentile(sorted_lengths, 0.95))
        print("Maximum:", max(token_lengths))

    print("\n[4] Issue summary")

    print("Empty chunks:", len(empty_chunks))
    print("Short chunks (<20 tokens):", len(short_chunks))
    print("Over-limit chunks:", len(over_limit_chunks))
    print("Invalid Unicode chunks:", len(invalid_unicode_chunks))
    print("Control character chunks:", len(set(control_character_chunks)))
    print("HTML-containing chunks:", len(html_chunks))
    print("Missing GeneralQA metadata:", len(missing_metadata_chunks))
    print("Missing GeneralQA source IDs:", len(missing_source_chunks))
    print("Missing chunk IDs:", len(missing_id_chunks))
    print("Serialization errors:", len(serialization_errors))

    print("\n[5] Chunk type distribution")

    type_counts = Counter(
        chunk.get("chunk_type", "MISSING")
        for chunk in chunks
    )

    for chunk_type, count in sorted(type_counts.items()):
        print(f"{chunk_type}: {count}")

    print("\n[6] Detailed over-limit chunks")

    for item in over_limit_chunks:
        print(
            item["chunk_id"],
            "| Tokens:", item["token_count"],
            "| Excess:", item["excess_tokens"]
        )

    print("\n[7] Determining readiness")

    blocking_issues = (
        empty_chunks
        or over_limit_chunks
        or invalid_unicode_chunks
        or control_character_chunks
        or missing_metadata_chunks
        or serialization_errors
        or missing_source_chunks
        or missing_id_chunks
    )

    status = "REVIEW_REQUIRED" if blocking_issues else "PASS"

    print("Embedding readiness:", status)

    audit = {
        "audit_name": "Integrated KB Embedding Readiness Audit",
        "version": "v1",
        "status": status,
        "embedding_model": MODEL_NAME,
        "maximum_token_limit": MAX_TOKENS,
        "chunk_count": len(chunks),
        "token_statistics": {
            "tokenized_chunks": len(token_lengths),
            "minimum": min(token_lengths) if token_lengths else None,
            "median": (
                percentile(sorted(token_lengths), 0.50)
                if token_lengths else None
            ),
            "p90": (
                percentile(sorted(token_lengths), 0.90)
                if token_lengths else None
            ),
            "p95": (
                percentile(sorted(token_lengths), 0.95)
                if token_lengths else None
            ),
            "maximum": max(token_lengths) if token_lengths else None
        },
        "issue_counts": {
            "empty_chunks": len(empty_chunks),
            "short_chunks": len(short_chunks),
            "over_limit_chunks": len(over_limit_chunks),
            "invalid_unicode_chunks": len(invalid_unicode_chunks),
            "control_character_chunks": len(set(control_character_chunks)),
            "html_chunks": len(html_chunks),
            "missing_metadata_chunks": len(missing_metadata_chunks),
            "missing_source_chunks": len(missing_source_chunks),
            "missing_id_chunks": len(missing_id_chunks),
            "serialization_errors": len(serialization_errors)
        },
        "chunk_type_counts": dict(type_counts),
        "over_limit_details": over_limit_chunks,
        "short_chunk_details": short_chunks,
        "empty_chunk_ids": empty_chunks,
        "invalid_unicode_chunk_ids": invalid_unicode_chunks,
        "control_character_chunk_ids": sorted(set(control_character_chunks)),
        "html_chunk_ids": html_chunks,
        "missing_metadata_chunk_ids": missing_metadata_chunks,
        "missing_source_chunk_ids": missing_source_chunks,
        "missing_id_indices": missing_id_chunks,
        "serialization_errors": serialization_errors,
        "chunk_reports": chunk_reports
    }

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Audit file already exists: {OUTPUT_FILE}"
        )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("AUDIT COMPLETE")
    print("=" * 75)

    print("Status:", status)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
