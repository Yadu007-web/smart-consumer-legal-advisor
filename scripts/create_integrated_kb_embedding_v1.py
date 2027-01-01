import json
import re
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_v1.json"
)

OUTPUT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v1.json"
)

AUDIT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "integrated_kb_embedding_split_audit_v1.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 512

# Only these five chunks will be split.
SPLIT_RULES = {
    "CPA_2019_S021": r"(?m)^\s*\(\d+\)",
    "CPA_2019_S047": r"(?m)^\s*\(\d+\)",
    "CPA_2019_S065": r"(?m)^\s*\(\d+\)",
    "CPA_2019_S102": r"(?m)^\s*\([a-q]\)",
    "ECOM_2020_R03": r"(?m)^\s*\([a-l]\)"
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def split_exact_text(text, pattern):
    """
    Split at legal subsection/definition boundaries.

    Every character from the original text is retained.
    No wording is added, removed or rewritten.
    """
    matches = list(re.finditer(pattern, text))

    if len(matches) < 2:
        raise ValueError(
            f"Insufficient legal boundaries found: {pattern}"
        )

    segments = []

    # Preserve heading and introductory text in first segment.
    first_start = 0

    for index, match in enumerate(matches):
        start = match.start()

        if index == 0:
            continue

        previous_start = matches[index - 1].start()

        segment = text[previous_start:start]

        if segment.strip():
            segments.append(segment)

    final_segment = text[matches[-1].start():]

    if final_segment.strip():
        segments.append(final_segment)

    # Preserve text preceding the first boundary.
    prefix = text[:matches[0].start()]

    if prefix.strip():
        segments.insert(0, prefix)

    reconstructed = "".join(segments)

    if reconstructed != text:
        raise ValueError(
            "Text preservation failure during splitting."
        )

    return segments


def main():
    print("=" * 75)
    print("INTEGRATED KB EMBEDDING PREPARATION V1")
    print("=" * 75)

    original_chunks = load_json(INPUT_FILE)

    print("\n[1] Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Model:", MODEL_NAME)
    print("Token limit:", MAX_TOKENS)

    print("\n[2] Validating target chunks...")

    original_lookup = {
        chunk["chunk_id"]: chunk
        for chunk in original_chunks
    }

    for chunk_id in SPLIT_RULES:
        if chunk_id not in original_lookup:
            raise ValueError(
                f"Target chunk not found: {chunk_id}"
            )

    print("All five target chunks found.")

    print("\n[3] Creating embedding-ready chunks...")

    output_chunks = []
    split_audit = []

    for chunk in original_chunks:

        chunk_id = chunk["chunk_id"]

        if chunk_id not in SPLIT_RULES:
            output_chunks.append(chunk.copy())
            continue

        print("\nSplitting:", chunk_id)

        original_text = chunk["text"]
        pattern = SPLIT_RULES[chunk_id]

        segments = split_exact_text(
            original_text,
            pattern
        )

        child_records = []

        for index, segment in enumerate(segments, start=1):

            child_id = (
                f"{chunk_id}__EMB{index:02d}"
            )

            token_count = len(
                tokenizer(
                    segment,
                    add_special_tokens=True,
                    truncation=False
                )["input_ids"]
            )

            if token_count > MAX_TOKENS:
                raise ValueError(
                    f"Child exceeds token limit: "
                    f"{child_id} ({token_count} tokens)"
                )

            child = chunk.copy()

            child["chunk_id"] = child_id
            child["text"] = segment

            child["parent_chunk_id"] = chunk_id
            child["embedding_chunk_index"] = index
            child["embedding_chunk_count"] = len(segments)
            child["embedding_chunking_strategy"] = (
                "legal_boundary_split_v1"
            )

            child_records.append(child)
            output_chunks.append(child)

            print(
                f"  {child_id}: "
                f"{token_count} tokens"
            )

        # Verify exact reconstruction.
        reconstructed = "".join(
            child["text"]
            for child in child_records
        )

        if reconstructed != original_text:
            raise ValueError(
                f"Original text not preserved: {chunk_id}"
            )

        split_audit.append({
            "parent_chunk_id": chunk_id,
            "parent_token_count": len(
                tokenizer(
                    original_text,
                    add_special_tokens=True,
                    truncation=False
                )["input_ids"]
            ),
            "child_count": len(child_records),
            "children": [
                {
                    "chunk_id": child["chunk_id"],
                    "token_count": len(
                        tokenizer(
                            child["text"],
                            add_special_tokens=True,
                            truncation=False
                        )["input_ids"]
                    )
                }
                for child in child_records
            ],
            "exact_text_reconstruction": True
        })

    print("\n[4] Global validation...")

    ids = [
        chunk["chunk_id"]
        for chunk in output_chunks
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs detected.")

    token_lengths = []

    for chunk in output_chunks:
        count = len(
            tokenizer(
                chunk["text"],
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )

        token_lengths.append(count)

        if count > MAX_TOKENS:
            raise ValueError(
                f"Over-limit chunk: {chunk['chunk_id']} "
                f"({count} tokens)"
            )

        if not chunk["text"].strip():
            raise ValueError(
                f"Empty chunk: {chunk['chunk_id']}"
            )

    # Confirm that every original unsplit chunk is unchanged.
    for original in original_chunks:

        original_id = original["chunk_id"]

        if original_id in SPLIT_RULES:
            continue

        matching = [
            chunk for chunk in output_chunks
            if chunk["chunk_id"] == original_id
        ]

        if len(matching) != 1:
            raise ValueError(
                f"Unsplit chunk missing or duplicated: {original_id}"
            )

        if matching[0] != original:
            raise ValueError(
                f"Unsplit chunk modified: {original_id}"
            )

    print("Unique IDs: PASS")
    print("No empty chunks: PASS")
    print("All chunks within token limit: PASS")
    print("Unsplit chunks preserved: PASS")
    print("Split text reconstruction: PASS")

    print("\n[5] Writing output...")

    if OUTPUT_FILE.exists() or AUDIT_FILE.exists():
        raise FileExistsError(
            "Output already exists. No files overwritten."
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    audit = {
        "audit_name": "Integrated KB Embedding Split Audit",
        "version": "v1",
        "status": "PASS",
        "model": MODEL_NAME,
        "maximum_tokens": MAX_TOKENS,
        "original_chunk_count": len(original_chunks),
        "final_chunk_count": len(output_chunks),
        "chunks_split": len(split_audit),
        "split_details": split_audit,
        "maximum_final_token_count": max(token_lengths),
        "over_limit_chunks": 0,
        "empty_chunks": 0,
        "unique_ids": len(ids) == len(set(ids)),
        "all_split_text_preserved": True,
        "all_unsplit_chunks_preserved": True
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            output_chunks,
            f,
            indent=2,
            ensure_ascii=False
        )

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            audit,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 75)
    print("EMBEDDING PREPARATION COMPLETE")
    print("=" * 75)

    print("Original chunks:", len(original_chunks))
    print("Final chunks:", len(output_chunks))
    print("Chunks split:", len(split_audit))
    print("Maximum token count:", max(token_lengths))
    print("Output:", OUTPUT_FILE)
    print("Audit:", AUDIT_FILE)
    print("Status: PASS")


if __name__ == "__main__":
    main()