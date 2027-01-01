import json
import hashlib
from pathlib import Path

import faiss
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data/knowledge_base/embeddings/integrated_v1"
OUTPUT_DIR = ROOT / "data/knowledge_base/vector_store/faiss_v1"

EMBEDDINGS_FILE = INPUT_DIR / "embeddings.npy"
INDEX_FILE = INPUT_DIR / "embedding_index.json"

FAISS_FILE = OUTPUT_DIR / "legal_knowledge_base.index"
MAPPING_FILE = OUTPUT_DIR / "faiss_row_mapping.json"
AUDIT_FILE = OUTPUT_DIR / "faiss_build_audit.json"

EXPECTED_SHAPE = (431, 384)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def main():

    print("=" * 75)
    print("FAISS VECTOR INDEX BUILD")
    print("=" * 75)

    for path in [EMBEDDINGS_FILE, INDEX_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1] Loading embeddings and source index...")

    embeddings = np.load(
        EMBEDDINGS_FILE,
        allow_pickle=False
    )

    with open(INDEX_FILE, encoding="utf-8") as f:
        source_index = json.load(f)

    if embeddings.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    if len(source_index) != len(embeddings):
        raise ValueError("Embedding/index count mismatch.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values detected.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embeddings are not normalized.")

    chunk_ids = [
        item["chunk_id"] for item in source_index
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs in source mapping.")

    print("Embedding shape:", embeddings.shape)
    print("Source mappings:", len(source_index))

    print("\n[2] Creating FAISS index...")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    vectors = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    index.add(vectors)

    print("Index type: IndexFlatIP")
    print("Dimension:", index.d)
    print("Vectors added:", index.ntotal)

    if index.ntotal != len(source_index):
        raise ValueError("FAISS vector count mismatch.")

    print("\n[3] Saving index and row mapping...")

    mapping = {
        "version": "faiss_mapping_v1",
        "index_type": "IndexFlatIP",
        "metric": "inner_product_on_normalized_vectors",
        "total_vectors": len(source_index),
        "dimension": dimension,
        "rows": source_index
    }

    faiss.write_index(index, str(FAISS_FILE))

    with open(MAPPING_FILE, "w", encoding="utf-8") as f:
        json.dump(
            mapping,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n[4] Reopening saved index...")

    reopened = faiss.read_index(str(FAISS_FILE))

    with open(MAPPING_FILE, encoding="utf-8") as f:
        reopened_mapping = json.load(f)

    checks = {
        "index_file_reopened": reopened.ntotal == len(embeddings),
        "index_dimension_correct": reopened.d == dimension,
        "mapping_count_correct": (
            len(reopened_mapping["rows"]) == len(embeddings)
        ),
        "mapping_order_preserved": (
            [
                row["chunk_id"]
                for row in reopened_mapping["rows"]
            ] == chunk_ids
        ),
        "index_type_correct": (
            type(reopened).__name__ == "IndexFlatIP"
        )
    }

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    if not all(checks.values()):
        raise RuntimeError("FAISS validation failed.")

    audit = {
        "version": "faiss_v1",
        "faiss_version": faiss.__version__,
        "index_type": "IndexFlatIP",
        "similarity_metric": "cosine_similarity",
        "embedding_dimension": dimension,
        "vector_count": index.ntotal,
        "embedding_source_sha256": sha256_file(EMBEDDINGS_FILE),
        "source_mapping_sha256": sha256_file(INDEX_FILE),
        "faiss_index_sha256": sha256_file(FAISS_FILE),
        "checks": checks,
        "overall": "PASS"
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            audit,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 75)
    print("FAISS INDEX BUILD COMPLETE")
    print("=" * 75)

    print("Vectors:", index.ntotal)
    print("Dimensions:", index.d)
    print("Index:", FAISS_FILE)
    print("Mapping:", MAPPING_FILE)
    print("Audit:", AUDIT_FILE)


if __name__ == "__main__":
    main()