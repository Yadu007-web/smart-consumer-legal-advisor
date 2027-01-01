import json
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]

V1_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v1.json"
)

V2_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v2.json"
)

SOURCE_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_v1.json"
)

OUTPUT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

AUDIT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    / "embedding_dataset_v3_repair_audit.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TARGET_LIMIT = 220

MISSING_PARENTS = [
    "CPA_2019_S021",
    "CPA_2019_S047",
    "CPA_2019_S065",
    "CPA_2019_S102",
    "ECOM_2020_R03",
]


def main():

    print("=" * 75)
    print("EMBEDDING DATASET V3 REPAIR")
    print("=" * 75)

    for file in [V1_FILE, V2_FILE, SOURCE_FILE]:
        if not file.exists():
            raise FileNotFoundError(file)

    if OUTPUT_FILE.exists() or AUDIT_FILE.exists():
        raise FileExistsError(
            "V3 output or audit already exists. Nothing overwritten."
        )

    print("\n[1] Loading datasets...")

    with open(V1_FILE, "r", encoding="utf-8") as f:
        v1 = json.load(f)

    with open(V2_FILE, "r", encoding="utf-8") as f:
        v2 = json.load(f)

    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        source = json.load(f)

    v1_map = {c["chunk_id"]: c for c in v1}
    source_map = {c["chunk_id"]: c for c in source}

    output = [dict(c) for c in v2]
    output_map = {c["chunk_id"]: c for c in output}

    print("V1 records:", len(v1))
    print("V2 records:", len(v2))
    print("Original integrated source records:", len(source))

    print("\n[2] Restoring overwritten metadata...")

    restored_fields = []

    original_id = "CPA_2019_S065__EMB03"

    if original_id not in v1_map or original_id not in output_map:
        raise ValueError(
            f"Required chunk missing: {original_id}"
        )

    fields_to_restore = [
        "embedding_chunk_count",
        "embedding_chunking_strategy",
    ]

    for field in fields_to_restore:

        original_value = v1_map[original_id].get(field)

        output_map[original_id][field] = original_value

        restored_fields.append({
            "chunk_id": original_id,
            "field": field,
            "restored_value": original_value
        })

        print(f"Restored {field}: {original_value}")

    print("\n[3] Restoring missing original parent records...")

    restored_parents = []

    for parent_id in MISSING_PARENTS:

        if parent_id not in source_map:
            raise ValueError(
                f"Parent not found in original source KB: {parent_id}"
            )

        if parent_id in output_map:
            print("Already present:", parent_id)
            continue

        parent = dict(source_map[parent_id])

        parent["embedding_eligible"] = False
        parent["embedding_exclusion_reason"] = (
            "Original parent provision retained for traceability; "
            "existing legal-boundary child chunks are used for embedding."
        )

        parent["embedding_parent_restored_in_v3"] = True

        output.append(parent)
        output_map[parent_id] = parent

        restored_parents.append(parent_id)

        print("Restored:", parent_id)

    print("\n[4] Validating parent-child relationships...")

    child_groups = defaultdict(list)

    for chunk in output:

        parent_id = chunk.get("parent_chunk_id")

        if parent_id:
            child_groups[parent_id].append(chunk)

    missing_parents = [
        parent_id
        for parent_id in child_groups
        if parent_id not in output_map
    ]

    if missing_parents:
        raise ValueError(
            f"Missing parent records remain: {missing_parents}"
        )

    print("Parent groups:", len(child_groups))
    print("Missing parents:", len(missing_parents))

    print("\n[5] Validating embedding token limits...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    eligible = [
        c for c in output
        if c.get("embedding_eligible") is True
    ]

    oversized = []

    for chunk in eligible:

        count = len(
            tokenizer(
                chunk["text"],
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )

        chunk["token_count"] = count

        if count > TARGET_LIMIT:
            oversized.append({
                "chunk_id": chunk["chunk_id"],
                "token_count": count
            })

    if oversized:
        raise ValueError(
            f"Embedding chunks exceed limit: {oversized}"
        )

    print("Embedding-eligible chunks:", len(eligible))
    print("Oversized chunks:", len(oversized))

    print("\n[6] Validating unique IDs...")

    ids = [c["chunk_id"] for c in output]

    duplicates = len(ids) - len(set(ids))

    if duplicates:
        raise ValueError(
            f"Duplicate chunk IDs detected: {duplicates}"
        )

    print("Output records:", len(output))
    print("Duplicate IDs:", duplicates)

    print("\n[7] Saving V3 dataset...")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=2
        )

    audit = {
        "version": "embedding_v3",
        "input_v1_count": len(v1),
        "input_v2_count": len(v2),
        "source_kb_count": len(source),
        "output_count": len(output),
        "embedding_eligible_count": len(eligible),
        "restored_parent_count": len(restored_parents),
        "restored_parent_ids": restored_parents,
        "restored_metadata_fields": restored_fields,
        "parent_groups": len(child_groups),
        "missing_parent_ids": missing_parents,
        "oversized_embedding_chunks": oversized,
        "duplicate_ids": duplicates,
        "validation": {
            "metadata_restored": len(restored_fields) == 2,
            "all_missing_parents_restored": (
                len(restored_parents) == len(MISSING_PARENTS)
            ),
            "all_parent_links_resolve": not missing_parents,
            "all_embedding_chunks_within_220": not oversized,
            "all_ids_unique": duplicates == 0,
            "original_datasets_untouched": True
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
    print("V3 REPAIR SUMMARY")
    print("=" * 75)

    print("Output records:", len(output))
    print("Embedding-eligible:", len(eligible))
    print("Restored parents:", len(restored_parents))
    print("Restored metadata fields:", len(restored_fields))
    print("Missing parent links:", len(missing_parents))
    print("Oversized eligible chunks:", len(oversized))
    print("Duplicate IDs:", duplicates)

    print("\nValidation:")
    print(json.dumps(audit["validation"], indent=2))

    print("\nOutput:", OUTPUT_FILE)
    print("Audit:", AUDIT_FILE)

    print("\nV1 and V2 were not modified.")


if __name__ == "__main__":
    main()