import json
import hashlib
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_DIR = (
    ROOT / "data/knowledge_base/embeddings/integrated_v1"
)

EMBEDDINGS_FILE = OUTPUT_DIR / "embeddings.npy"
INDEX_FILE = OUTPUT_DIR / "embedding_index.json"
AUDIT_FILE = OUTPUT_DIR / "embedding_generation_audit.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32
TARGET_LIMIT = 220
EXPECTED_COUNT = 431
EXPECTED_DIMENSION = 384


def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def main():

    print("=" * 75)
    print("INTEGRATED KNOWLEDGE BASE EMBEDDING GENERATION")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT_DIR}\n"
            "Nothing will be overwritten."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1] Loading validated V3 dataset...")

    with open(INPUT_FILE, encoding="utf-8") as f:
        records = json.load(f)

    eligible = [
        record for record in records
        if record.get("embedding_eligible") is True
    ]

    print("Total records:", len(records))
    print("Embedding-eligible:", len(eligible))

    if len(eligible) != EXPECTED_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COUNT} eligible chunks, "
            f"found {len(eligible)}."
        )

    ids = [record["chunk_id"] for record in eligible]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    texts = [record["text"] for record in eligible]

    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Empty or invalid text detected.")

    print("\n[2] Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    model.max_seq_length = 256

    dimension = model.get_embedding_dimension()

    print("Model:", MODEL_NAME)
    print("Embedding dimension:", dimension)
    print("Maximum sequence length:", model.max_seq_length)

    if dimension != EXPECTED_DIMENSION:
        raise ValueError(
            f"Unexpected embedding dimension: {dimension}"
        )

    print("\n[3] Generating normalized embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    print("\nGenerated matrix shape:", embeddings.shape)

    if embeddings.shape != (
        EXPECTED_COUNT,
        EXPECTED_DIMENSION
    ):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    print("\n[4] Validating embeddings...")

    finite_values = bool(np.isfinite(embeddings).all())

    norms = np.linalg.norm(embeddings, axis=1)

    normalized = bool(
        np.allclose(norms, 1.0, atol=1e-4)
    )

    print("All values finite:", finite_values)
    print("All vectors normalized:", normalized)
    print("Minimum vector norm:", float(norms.min()))
    print("Maximum vector norm:", float(norms.max()))

    if not finite_values or not normalized:
        raise ValueError("Embedding validation failed.")

    print("\n[5] Creating row-to-chunk index...")

    index = []

    for row, record in enumerate(eligible):

        index.append({
            "row": row,
            "chunk_id": record["chunk_id"],
            "chunk_type": record.get("chunk_type"),
            "source_document": record.get("source_document"),
            "parent_chunk_id": record.get("parent_chunk_id"),
            "text_sha256": sha256_text(record["text"])
        })

    print("Index entries:", len(index))

    print("\n[6] Saving embeddings and index...")

    np.save(
        EMBEDDINGS_FILE,
        embeddings,
        allow_pickle=False
    )

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(
            index,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n[7] Reopening saved files for verification...")

    saved_embeddings = np.load(
        EMBEDDINGS_FILE,
        allow_pickle=False
    )

    with open(INDEX_FILE, encoding="utf-8") as f:
        saved_index = json.load(f)

    saved_integrity = (
        saved_embeddings.shape == embeddings.shape
        and np.array_equal(saved_embeddings, embeddings)
        and len(saved_index) == EXPECTED_COUNT
        and [x["chunk_id"] for x in saved_index] == ids
    )

    print("Saved matrix shape:", saved_embeddings.shape)
    print("Saved index entries:", len(saved_index))
    print("Saved files verified:", saved_integrity)

    if not saved_integrity:
        raise ValueError("Saved-file integrity verification failed.")

    audit = {
        "version": "integrated_embedding_v1",
        "input_dataset": str(INPUT_FILE),
        "model": MODEL_NAME,
        "embedding_dimension": dimension,
        "max_sequence_length": model.max_seq_length,
        "target_chunk_limit": TARGET_LIMIT,
        "batch_size": BATCH_SIZE,
        "total_source_records": len(records),
        "eligible_chunks": len(eligible),
        "excluded_chunks": len(records) - len(eligible),
        "embedding_matrix_shape": list(embeddings.shape),
        "dtype": str(embeddings.dtype),
        "normalized_embeddings": normalized,
        "finite_values": finite_values,
        "saved_file_integrity": saved_integrity,
        "embeddings_generated": True,
        "status": "PASS"
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            audit,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 75)
    print("EMBEDDING GENERATION COMPLETE")
    print("=" * 75)

    print("Chunks embedded:", len(eligible))
    print("Embedding dimensions:", dimension)
    print("Matrix shape:", embeddings.shape)
    print("Normalized:", normalized)
    print("Integrity:", saved_integrity)

    print("\nOutput files:")
    print(EMBEDDINGS_FILE)
    print(INDEX_FILE)
    print(AUDIT_FILE)


if __name__ == "__main__":
    main()