
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
)

V2_FILE = BASE_DIR / "generalqa_chunks_candidate_v2.json"
V3_FILE = BASE_DIR / "generalqa_chunks_candidate_v3.json"

AUDIT_FILE = BASE_DIR / "generalqa_candidate_v3_integrity_audit.json"

TARGET_IDS = {"GENERAL_036", "GENERAL_046"}


def load_chunks(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = {}

    def walk(obj):
        if isinstance(obj, dict):
            metadata = obj.get("metadata")

            if (
                isinstance(metadata, dict)
                and metadata.get("source_entry_id")
                and isinstance(obj.get("text"), str)
            ):
                source_id = metadata["source_entry_id"]

                if source_id in chunks:
                    raise ValueError(
                        f"Duplicate source ID: {source_id}"
                    )

                chunks[source_id] = obj

            for value in obj.values():
                if isinstance(value, (dict, list)):
                    walk(value)

        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    return data, chunks


def main():
    print("=" * 68)
    print("GENERALQA CANDIDATE V3 INDEPENDENT INTEGRITY AUDIT")
    print("=" * 68)

    checks = {}

    print("\n[1/6] Loading candidates...")

    v2_data, v2 = load_chunks(V2_FILE)
    v3_data, v3 = load_chunks(V3_FILE)

    checks["candidate_v2_loaded"] = bool(v2)
    checks["candidate_v3_loaded"] = bool(v3)

    print(f"V2 chunks: {len(v2)}")
    print(f"V3 chunks: {len(v3)}")

    print("\n[2/6] Checking corpus integrity...")

    checks["same_chunk_count"] = len(v2) == len(v3)
    checks["same_source_ids"] = set(v2) == set(v3)

    print("Same chunk count:", checks["same_chunk_count"])
    print("Same source IDs:", checks["same_source_ids"])

    print("\n[3/6] Checking modified entries...")

    modified = []

    if set(v2) == set(v3):
        for source_id in v2:
            if v2[source_id]["text"] != v3[source_id]["text"]:
                modified.append(source_id)

    checks["only_expected_chunks_modified"] = (
        set(modified) == TARGET_IDS
    )

    print("Modified entries:", modified)
    print(
        "Only GENERAL_036 and GENERAL_046 modified:",
        checks["only_expected_chunks_modified"]
    )

    print("\n[4/6] Checking original content...")

    original_content_checks = {}

    for source_id in TARGET_IDS:
        old = v2[source_id]
        new = v3[source_id]

        original_content_checks[source_id] = {
            "original_text_preserved": new["text"].startswith(
                old["text"]
            ),
            "question_preserved": (
                old["metadata"].get("question")
                == new["metadata"].get("question")
            ),
            "original_answer_preserved": (
                old["metadata"].get("original_answer")
                == new["metadata"].get("original_answer")
            ),
            "chunk_id_preserved": (
                old["metadata"].get("chunk_id")
                == new["metadata"].get("chunk_id")
            ),
        }

    checks["target_original_content_preserved"] = all(
        all(result.values())
        for result in original_content_checks.values()
    )

    print(json.dumps(original_content_checks, indent=2))

    print("\n[5/6] Checking non-target entries and metadata...")

    non_target_checks = {}

    for source_id in set(v2) - TARGET_IDS:
        non_target_checks[source_id] = (
            v2[source_id] == v3[source_id]
        )

    checks["all_non_target_chunks_unchanged"] = all(
        non_target_checks.values()
    )

    target_metadata_checks = {}

    for source_id in TARGET_IDS:
        old_metadata = dict(v2[source_id]["metadata"])
        new_metadata = dict(v3[source_id]["metadata"])

        augmentation = new_metadata.pop(
            "retrieval_augmentation",
            None
        )

        target_metadata_checks[source_id] = (
            old_metadata == new_metadata
            and isinstance(augmentation, dict)
            and augmentation.get("version") == "v3"
            and augmentation.get("type") == "retrieval_context_only"
        )

    checks["target_metadata_preserved"] = all(
        target_metadata_checks.values()
    )

    print(
        "All non-target chunks unchanged:",
        checks["all_non_target_chunks_unchanged"]
    )
    print(
        "Target metadata preserved:",
        checks["target_metadata_preserved"]
    )

    print("\n[6/6] Checking retrieval-context additions...")

    context_checks = {}

    for source_id in TARGET_IDS:
        text = v3[source_id]["text"]

        context_checks[source_id] = (
            "Retrieval context:" in text
            and len(text) > len(v2[source_id]["text"])
        )

    checks["retrieval_context_present"] = all(
        context_checks.values()
    )

    print(context_checks)

    failed = [
        name for name, result in checks.items()
        if not result
    ]

    result = {
        "audit_name": "GeneralQA Candidate V3 Independent Integrity Audit",
        "candidate_v2": str(V2_FILE.relative_to(PROJECT_ROOT)),
        "candidate_v3": str(V3_FILE.relative_to(PROJECT_ROOT)),
        "total_chunks_v2": len(v2),
        "total_chunks_v3": len(v3),
        "modified_source_ids": modified,
        "expected_modified_source_ids": sorted(TARGET_IDS),
        "checks": checks,
        "failed_checks": failed,
        "result": "PASS" if not failed else "FAIL",
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 68)
    print("AUDIT RESULT:", result["result"])
    print("Failed checks:", len(failed))
    print("Audit saved:", AUDIT_FILE)
    print("=" * 68)

    if failed:
        raise SystemExit("Candidate V3 integrity audit failed.")


if __name__ == "__main__":
    main()
