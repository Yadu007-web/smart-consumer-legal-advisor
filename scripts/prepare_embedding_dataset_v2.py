import json
import re
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v1.json"
)

OUTPUT_DIR = (
    ROOT
    / "data/knowledge_base/chunks/integrated/"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "all_legal_chunks_with_generalqa_embedding_v2.json"
)

AUDIT_FILE = (
    OUTPUT_DIR
    / "embedding_dataset_v2_preparation_audit.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TARGET_LIMIT = 220


def token_count(tokenizer, text):
    return len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    )


def split_into_sentences(text):
    """
    Split at sentence boundaries while retaining the original text.
    Legal subsection markers are also treated as preferred boundaries.
    """

    pattern = (
        r'(?<=[.!?])\s+'
        r'|(?<=;)\s+(?=\([a-z0-9ivx]+\))'
        r'|\n(?=\s*\(\d+\))'
        r'|\n(?=\s*\([a-z]\))'
    )

    parts = re.split(pattern, text)

    return [part for part in parts if part.strip()]


def split_long_atom(atom, tokenizer):
    """
    Fallback for a single sentence or legal clause exceeding the limit.
    Splits at whitespace boundaries without truncating tokenizer output.
    """

    words = list(re.finditer(r'\S+', atom))

    result = []
    current_start = None
    current_end = None

    for word in words:

        if current_start is None:
            current_start = word.start()
            current_end = word.end()
            continue

        candidate = atom[current_start:word.end()]

        if token_count(tokenizer, candidate) <= TARGET_LIMIT:
            current_end = word.end()

        else:
            current = atom[current_start:current_end].strip()

            if current:
                result.append(current)

            current_start = word.start()
            current_end = word.end()

            single_word = atom[current_start:current_end]

            if token_count(tokenizer, single_word) > TARGET_LIMIT:
                raise ValueError(
                    "A single tokenized word exceeds the target limit."
                )

    if current_start is not None:
        final_part = atom[current_start:current_end].strip()

        if final_part:
            result.append(final_part)

    return result


def split_text(text, tokenizer):
    """
    Pack sentence/legal-boundary units into chunks of at most 220 tokens.
    """

    atoms = split_into_sentences(text)

    pieces = []

    for atom in atoms:

        if token_count(tokenizer, atom) <= TARGET_LIMIT:
            pieces.append(atom)

        else:
            pieces.extend(
                split_long_atom(atom, tokenizer)
            )

    chunks = []
    current = ""

    for piece in pieces:

        candidate = (
            piece
            if not current
            else current + " " + piece
        )

        if token_count(tokenizer, candidate) <= TARGET_LIMIT:
            current = candidate

        else:

            if current.strip():
                chunks.append(current.strip())

            if token_count(tokenizer, piece) > TARGET_LIMIT:
                raise ValueError(
                    "Oversized piece remained after fallback splitting."
                )

            current = piece

    if current.strip():
        chunks.append(current.strip())

    return chunks


def main():

    print("=" * 75)
    print("EMBEDDING DATASET PREPARATION V2")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Output already exists. Nothing overwritten:\n{OUTPUT_FILE}"
        )

    if AUDIT_FILE.exists():
        raise FileExistsError(
            f"Audit already exists. Nothing overwritten:\n{AUDIT_FILE}"
        )

    print("\n[1] Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Model:", MODEL_NAME)
    print("Target token limit:", TARGET_LIMIT)

    print("\n[2] Loading V1 dataset...")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        original_chunks = json.load(f)

    if not isinstance(original_chunks, list):
        raise ValueError("Expected a list of chunks.")

    print("Input chunks:", len(original_chunks))

    original_ids = [
        chunk["chunk_id"]
        for chunk in original_chunks
    ]

    if len(original_ids) != len(set(original_ids)):
        raise ValueError("Duplicate chunk IDs in input.")

    print("\n[3] Identifying existing parent-child relationships...")

    all_ids = set(original_ids)

    parent_ids = {
        chunk.get("parent_chunk_id")
        for chunk in original_chunks
        if chunk.get("parent_chunk_id")
    }

    children_by_parent = Counter(
        chunk.get("parent_chunk_id")
        for chunk in original_chunks
        if chunk.get("parent_chunk_id")
    )

    print("Existing child chunks:", sum(children_by_parent.values()))
    print("Parents with children:", len(parent_ids))

    print("\n[4] Preparing embedding records...")

    output_chunks = []

    split_records = []
    excluded_parents = []
    oversized_remaining = []

    generated_ids = set(all_ids)

    for position, original in enumerate(original_chunks, start=1):

        chunk = dict(original)

        chunk_id = chunk["chunk_id"]
        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty text in {chunk_id}")

        count = token_count(tokenizer, text)

        # Preserve parent records for traceability.
        # Their existing children are used for embedding instead.
        if chunk_id in parent_ids:

            chunk["embedding_eligible"] = False
            chunk["embedding_exclusion_reason"] = (
                "Parent retained for traceability; child chunks exist."
            )

            output_chunks.append(chunk)
            excluded_parents.append(chunk_id)

            continue

        # Existing leaf chunks already within the target.
        if count <= TARGET_LIMIT:

            chunk["embedding_eligible"] = True
            chunk["token_count"] = count

            output_chunks.append(chunk)

            continue

        # Oversized leaf: split into smaller embedding chunks.
        child_texts = split_text(text, tokenizer)

        if len(child_texts) < 2:
            raise ValueError(
                f"Expected multiple children for oversized chunk: {chunk_id}"
            )

        child_ids = []

        for index, child_text in enumerate(child_texts, start=1):

            child_id = f"{chunk_id}__V2EMB{index:02d}"

            if child_id in generated_ids:
                raise ValueError(
                    f"Generated ID collision: {child_id}"
                )

            generated_ids.add(child_id)
            child_ids.append(child_id)

            child_count = token_count(tokenizer, child_text)

            if child_count > TARGET_LIMIT:
                raise ValueError(
                    f"Child exceeds limit: {child_id} ({child_count})"
                )

            child = dict(chunk)

            child["chunk_id"] = child_id
            child["parent_chunk_id"] = chunk_id
            child["text"] = child_text

            child["embedding_chunk_index"] = index
            child["embedding_chunk_count"] = len(child_texts)

            child["embedding_chunking_strategy"] = (
                "sentence_and_legal_boundary_split_v2"
            )

            child["embedding_eligible"] = True
            child["token_count"] = child_count

            child["embedding_source_chunk_id"] = chunk_id

            output_chunks.append(child)

        # Keep original full text as a traceability record.
        chunk["embedding_eligible"] = False
        chunk["embedding_exclusion_reason"] = (
            "Original oversized parent replaced by V2 embedding children."
        )

        chunk["embedding_chunk_count"] = len(child_texts)
        chunk["embedding_chunking_strategy"] = (
            "sentence_and_legal_boundary_split_v2"
        )

        output_chunks.append(chunk)

        split_records.append({
            "parent_chunk_id": chunk_id,
            "original_token_count": count,
            "child_count": len(child_texts),
            "child_ids": child_ids,
            "child_token_counts": [
                token_count(tokenizer, child_text)
                for child_text in child_texts
            ]
        })

        print(
            f"[{position}/{len(original_chunks)}] "
            f"Split {chunk_id}: {count} tokens -> "
            f"{len(child_texts)} children"
        )

    print("\n[5] Validating embedding-eligible chunks...")

    eligible = [
        chunk for chunk in output_chunks
        if chunk.get("embedding_eligible") is True
    ]

    for chunk in eligible:

        actual_count = token_count(
            tokenizer,
            chunk["text"]
        )

        if actual_count > TARGET_LIMIT:
            oversized_remaining.append({
                "chunk_id": chunk["chunk_id"],
                "token_count": actual_count
            })

        chunk["token_count"] = actual_count

    output_ids = [
        chunk["chunk_id"]
        for chunk in output_chunks
    ]

    duplicate_ids = (
        len(output_ids) - len(set(output_ids))
    )

    if duplicate_ids:
        raise ValueError("Duplicate IDs detected in output.")

    if oversized_remaining:
        raise ValueError(
            f"{len(oversized_remaining)} embedding chunks still exceed "
            f"{TARGET_LIMIT} tokens."
        )

    print("\n[6] Saving V2 dataset...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            output_chunks,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n[7] Creating preparation audit...")

    token_counts = [
        chunk["token_count"]
        for chunk in eligible
    ]

    audit = {
        "dataset_version": "embedding_v2",
        "input_file": str(INPUT_FILE.relative_to(ROOT)),
        "output_file": str(OUTPUT_FILE.relative_to(ROOT)),
        "model_name": MODEL_NAME,
        "target_token_limit": TARGET_LIMIT,
        "input_chunk_count": len(original_chunks),
        "output_record_count": len(output_chunks),
        "embedding_eligible_count": len(eligible),
        "excluded_parent_count": len(excluded_parents),
        "newly_split_parent_count": len(split_records),
        "new_child_count": sum(
            record["child_count"]
            for record in split_records
        ),
        "unique_output_ids": len(set(output_ids)),
        "duplicate_output_ids": duplicate_ids,
        "oversized_embedding_chunks": oversized_remaining,
        "minimum_embedding_tokens": min(token_counts) if token_counts else 0,
        "maximum_embedding_tokens": max(token_counts) if token_counts else 0,
        "split_records": split_records,
        "excluded_parent_ids": excluded_parents,
        "validation": {
            "all_embedding_chunks_within_target": (
                len(oversized_remaining) == 0
            ),
            "all_ids_unique": duplicate_ids == 0,
            "source_dataset_untouched": True
        }
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            audit,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 75)
    print("EMBEDDING DATASET V2 SUMMARY")
    print("=" * 75)

    print("Original records:", len(original_chunks))
    print("Output records:", len(output_chunks))
    print("Embedding-eligible chunks:", len(eligible))
    print("Excluded parent records:", len(excluded_parents))
    print("Newly split parents:", len(split_records))
    print("New child chunks:", audit["new_child_count"])
    print("Maximum embedding tokens:", audit["maximum_embedding_tokens"])
    print("Oversized embedding chunks:", len(oversized_remaining))
    print("Duplicate IDs:", duplicate_ids)

    print("\nValidation:")
    print(json.dumps(audit["validation"], indent=2))

    print("\nOutput:")
    print(OUTPUT_FILE)

    print("\nAudit:")
    print(AUDIT_FILE)

    print("\nNo original files were modified.")


if __name__ == "__main__":
    main()