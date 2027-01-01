import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

MASTER_FILE = (
    ROOT / "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_cdrc_integrated.json"
)

GENERALQA_FILE = (
    ROOT / "data/knowledge_base/chunks/generalqa_candidate/"
    "generalqa_chunks_candidate_v4.json"
)

INTEGRATED_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_v1.json"
)

OUTPUT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "generalqa_master_integration_independent_audit_v2.json"
)


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    print("=" * 75)
    print("INDEPENDENT GENERALQA MASTER KB AUDIT V2")
    print("=" * 75)

    master = load_json(MASTER_FILE)
    generalqa_data = load_json(GENERALQA_FILE)
    integrated = load_json(INTEGRATED_FILE)

    generalqa = generalqa_data["chunks"]

    checks = {}
    failures = []

    def record(name, passed, detail=""):
        checks[name] = {
            "status": "PASS" if passed else "FAIL",
            "detail": detail
        }

        print(
            f"{name}: {'PASS' if passed else 'FAIL'}"
            + (f" | {detail}" if detail else "")
        )

        if not passed:
            failures.append(name)

    print("\n[1] Dataset counts")

    record(
        "master_count",
        len(master) == 291,
        f"Found {len(master)}"
    )

    record(
        "generalqa_count",
        len(generalqa) == 56,
        f"Found {len(generalqa)}"
    )

    record(
        "integrated_count",
        len(integrated) == 347,
        f"Found {len(integrated)}"
    )

    print("\n[2] Identifier integrity")

    integrated_ids = [
        chunk.get("chunk_id")
        for chunk in integrated
    ]

    record(
        "no_missing_ids",
        all(integrated_ids),
        f"Missing: {sum(not x for x in integrated_ids)}"
    )

    record(
        "unique_integrated_ids",
        len(integrated_ids) == len(set(integrated_ids)),
        f"Unique: {len(set(integrated_ids))}"
    )

    print("\n[3] Master KB preservation")

    integrated_master = integrated[:len(master)]

    master_unchanged = (
        integrated_master == master
    )

    record(
        "master_content_preserved",
        master_unchanged,
        f"Compared {len(master)} chunks"
    )

    print("\n[4] GeneralQA traceability")

    generalqa_lookup = {
        chunk["id"]: chunk
        for chunk in generalqa
    }

    integrated_generalqa = [
        chunk for chunk in integrated
        if chunk.get("chunk_type") == "general_qa"
    ]

    record(
        "generalqa_chunk_count",
        len(integrated_generalqa) == 56,
        f"Found {len(integrated_generalqa)}"
    )

    traceability_errors = []

    for chunk in integrated_generalqa:
        chunk_id = chunk["chunk_id"]

        original = generalqa_lookup.get(chunk_id)

        if original is None:
            traceability_errors.append(
                f"Missing source: {chunk_id}"
            )
            continue

        if chunk["text"] != original["text"]:
            traceability_errors.append(
                f"Text mismatch: {chunk_id}"
            )

        if (
            chunk.get("generalqa_metadata")
            != original.get("metadata")
        ):
            traceability_errors.append(
                f"Metadata mismatch: {chunk_id}"
            )

    record(
        "generalqa_source_traceability",
        len(traceability_errors) == 0,
        f"Errors: {len(traceability_errors)}"
    )

    print("\n[5] Metadata integrity")

    missing_metadata = []

    for chunk in integrated_generalqa:
        metadata = chunk.get("generalqa_metadata", {})

        required = [
            "source_entry_id",
            "question",
            "original_answer",
            "source_type",
            "primary_source_urls"
        ]

        for field in required:
            if field not in metadata:
                missing_metadata.append(
                    f"{chunk['chunk_id']}:{field}"
                )

    record(
        "generalqa_required_metadata",
        len(missing_metadata) == 0,
        f"Missing fields: {len(missing_metadata)}"
    )

    augmented_chunks = [
        chunk for chunk in integrated_generalqa
        if chunk.get("generalqa_metadata", {}).get(
            "retrieval_augmentation"
        )
    ]

    print(
        "Chunks with retrieval augmentation metadata:",
        len(augmented_chunks)
    )

    augmentation_valid = True

    for chunk in augmented_chunks:
        augmentation = (
            chunk["generalqa_metadata"]["retrieval_augmentation"]
        )

        if augmentation.get("original_text_preserved") is not True:
            augmentation_valid = False

        if augmentation.get("legal_answer_modified") is not False:
            augmentation_valid = False

    record(
        "retrieval_augmentation_metadata",
        augmentation_valid,
        f"Augmented chunks: {len(augmented_chunks)}"
    )

    print("\n[6] Text integrity")

    empty_text = [
        chunk.get("chunk_id")
        for chunk in integrated
        if not isinstance(chunk.get("text"), str)
        or not chunk.get("text", "").strip()
    ]

    record(
        "no_empty_text",
        len(empty_text) == 0,
        f"Empty chunks: {len(empty_text)}"
    )

    text_counter = Counter(
        chunk["text"].strip()
        for chunk in integrated
    )

    duplicate_text_count = sum(
        count - 1
        for count in text_counter.values()
        if count > 1
    )

    print(
        "Exact duplicate text instances:",
        duplicate_text_count
    )

    print("\n[7] Chunk type distribution")

    type_counts = Counter(
        chunk.get("chunk_type", "MISSING")
        for chunk in integrated
    )

    for chunk_type, count in sorted(type_counts.items()):
        print(f"{chunk_type}: {count}")

    record(
        "generalqa_chunk_type",
        type_counts.get("general_qa") == 56,
        f"Found {type_counts.get('general_qa', 0)}"
    )

    record(
        "no_missing_chunk_type",
        "MISSING" not in type_counts,
        f"Types: {len(type_counts)}"
    )

    print("\n[8] Source ID integrity")

    source_entry_ids = [
        chunk["generalqa_metadata"].get("source_entry_id")
        for chunk in integrated_generalqa
    ]

    record(
        "all_source_entry_ids_present",
        all(source_entry_ids),
        f"Found {len(source_entry_ids)}"
    )

    record(
        "unique_generalqa_source_entries",
        len(source_entry_ids) == len(set(source_entry_ids)),
        f"Unique: {len(set(source_entry_ids))}"
    )

    status = "PASS" if not failures else "FAIL"

    audit = {
        "audit_name": "Independent GeneralQA Master KB Audit",
        "version": "v2",
        "status": status,
        "counts": {
            "master_chunks": len(master),
            "generalqa_chunks": len(generalqa),
            "integrated_chunks": len(integrated),
            "augmented_generalqa_chunks": len(augmented_chunks),
            "exact_duplicate_text_instances": duplicate_text_count
        },
        "chunk_type_counts": dict(type_counts),
        "checks": checks,
        "traceability_errors": traceability_errors,
        "missing_metadata": missing_metadata,
        "empty_text_chunks": empty_text,
        "failed_checks": failures
    }

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Audit output already exists: {OUTPUT_FILE}"
        )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("INDEPENDENT AUDIT RESULT:", status)
    print("=" * 75)

    print("Passed checks:", len(checks) - len(failures))
    print("Failed checks:", len(failures))
    print("Audit saved:", OUTPUT_FILE)

    if failures:
        print("\nFailed checks:")
        for failure in failures:
            print("-", failure)


if __name__ == "__main__":
    main()