import json
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# GENERALQA CANDIDATE V4 — INDEPENDENT INTEGRITY AUDIT
#
# Compares Candidate V4 against Candidate V3.
# Does NOT modify either candidate or the master KB.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CANDIDATE_V3 = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_chunks_candidate_v3.json"
)

CANDIDATE_V4 = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_chunks_candidate_v4.json"
)

AUDIT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_candidate_v4_integrity_audit.json"
)

TARGET_ID = "GENERAL_046"


# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_chunks(obj, results=None):
    if results is None:
        results = []

    if isinstance(obj, dict):
        metadata = obj.get("metadata")

        if (
            isinstance(metadata, dict)
            and metadata.get("source_entry_id")
            and isinstance(obj.get("text"), str)
        ):
            results.append(obj)

        for value in obj.values():
            find_chunks(value, results)

    elif isinstance(obj, list):
        for item in obj:
            find_chunks(item, results)

    return results


def source_id(chunk):
    return chunk["metadata"]["source_entry_id"]


def chunk_id(chunk):
    return chunk.get("chunk_id")


def get_question(chunk):
    metadata = chunk.get("metadata", {})
    return metadata.get("question")


def get_original_answer(chunk):
    metadata = chunk.get("metadata", {})

    possible_keys = [
        "original_answer",
        "original_answer_text",
        "answer_original",
    ]

    for key in possible_keys:
        if key in metadata:
            return metadata[key]

    return None


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

print("=" * 70)
print("GENERALQA CANDIDATE V4 — INTEGRITY AUDIT")
print("=" * 70)

checks = {}


def record(name, condition):
    checks[name] = bool(condition)
    print(f"{name:<48}: {'PASS' if condition else 'FAIL'}")


# 1. File checks

print("\n[1/7] Checking candidate files...")

record("candidate_v3_exists", CANDIDATE_V3.exists())
record("candidate_v4_exists", CANDIDATE_V4.exists())

if not CANDIDATE_V3.exists() or not CANDIDATE_V4.exists():
    raise FileNotFoundError("Candidate V3 or V4 file is missing.")


# 2. Load candidates

print("\n[2/7] Loading candidates...")

v3_data = load_json(CANDIDATE_V3)
v4_data = load_json(CANDIDATE_V4)

v3_chunks = find_chunks(v3_data)
v4_chunks = find_chunks(v4_data)

print(f"Candidate V3 chunks: {len(v3_chunks)}")
print(f"Candidate V4 chunks: {len(v4_chunks)}")

record("chunk_count_preserved", len(v3_chunks) == len(v4_chunks))


# 3. Build source lookups

print("\n[3/7] Building source lookups...")

v3_ids = [source_id(c) for c in v3_chunks]
v4_ids = [source_id(c) for c in v4_chunks]

v3_lookup = {source_id(c): c for c in v3_chunks}
v4_lookup = {source_id(c): c for c in v4_chunks}

record(
    "v3_source_ids_unique",
    len(v3_ids) == len(set(v3_ids))
)

record(
    "v4_source_ids_unique",
    len(v4_ids) == len(set(v4_ids))
)

record(
    "source_ids_and_order_preserved",
    v3_ids == v4_ids
)

record(
    "target_exists_in_both",
    TARGET_ID in v3_lookup and TARGET_ID in v4_lookup
)

if TARGET_ID not in v3_lookup or TARGET_ID not in v4_lookup:
    raise ValueError("GENERAL_046 missing from one of the candidates.")


# 4. Check chunk IDs and non-target chunks

print("\n[4/7] Checking chunk preservation...")

chunk_ids_preserved = all(
    chunk_id(v3_lookup[sid]) == chunk_id(v4_lookup[sid])
    for sid in v3_ids
)

record("all_chunk_ids_preserved", chunk_ids_preserved)

non_target_ids = [
    sid for sid in v3_ids if sid != TARGET_ID
]

non_target_unchanged = all(
    v3_lookup[sid] == v4_lookup[sid]
    for sid in non_target_ids
)

record(
    "all_55_non_target_chunks_unchanged",
    non_target_unchanged
)


# 5. Inspect GENERAL_046

print("\n[5/7] Inspecting GENERAL_046...")

target_v3 = v3_lookup[TARGET_ID]
target_v4 = v4_lookup[TARGET_ID]

v3_text = target_v3["text"]
v4_text = target_v4["text"]

record(
    "original_v3_text_preserved_as_prefix",
    v4_text.startswith(v3_text)
)

record(
    "target_text_extended",
    len(v4_text) > len(v3_text)
)

record(
    "target_question_preserved",
    get_question(target_v3) == get_question(target_v4)
)

record(
    "target_original_answer_preserved",
    get_original_answer(target_v3)
    == get_original_answer(target_v4)
)

record(
    "target_chunk_id_preserved",
    chunk_id(target_v3) == chunk_id(target_v4)
)

# Existing V3 metadata must remain unchanged,
# except that V4 adds a new metadata key.

v3_metadata = target_v3["metadata"]
v4_metadata = target_v4["metadata"]

existing_metadata_preserved = all(
    key in v4_metadata and v4_metadata[key] == value
    for key, value in v3_metadata.items()
)

record(
    "all_existing_v3_metadata_preserved",
    existing_metadata_preserved
)

augmentation = v4_metadata.get("retrieval_augmentation_v4", {})

record(
    "v4_augmentation_metadata_present",
    isinstance(augmentation, dict)
    and augmentation.get("version") == "v4"
)

record(
    "augmentation_is_retrieval_only",
    augmentation.get("type") == "retrieval_context_only"
    and augmentation.get("legal_answer_modified") is False
)

record(
    "augmentation_targets_general046",
    augmentation.get("source_entry_id") == TARGET_ID
)


# 6. Check retrieval context

print("\n[6/7] Checking retrieval context...")

required_terms = [
    "defective mobile phone",
    "faulty mobile handset",
    "defective smartphone",
    "mobile phone stopped working after purchase",
    "faulty electronic goods",
    "defective electronic product",
    "mental agony",
]

missing_terms = [
    term for term in required_terms
    if term.lower() not in v4_text.lower()
]

record(
    "required_retrieval_terms_present",
    len(missing_terms) == 0
)

record(
    "retrieval_context_marker_present",
    "\n\nRetrieval context:\n" in v4_text
)

record(
    "v3_retrieval_context_retained",
    "Retrieval context:" in v3_text
    and v4_text.startswith(v3_text)
)


# 7. Final audit

print("\n[7/7] Final audit")
print("-" * 70)

passed = sum(checks.values())
failed = len(checks) - passed

for name, status in checks.items():
    print(f"{name:<48}: {'PASS' if status else 'FAIL'}")

audit = {
    "audit_name": "GENERALQA Candidate V4 Independent Integrity Audit",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "candidate_v3": str(CANDIDATE_V3),
    "candidate_v4": str(CANDIDATE_V4),
    "target_source_entry_id": TARGET_ID,
    "candidate_v3_chunk_count": len(v3_chunks),
    "candidate_v4_chunk_count": len(v4_chunks),
    "target_text_length_v3": len(v3_text),
    "target_text_length_v4": len(v4_text),
    "missing_retrieval_terms": missing_terms,
    "checks": checks,
    "passed": passed,
    "failed": failed,
    "result": "PASS" if failed == 0 else "FAIL",
    "master_kb_modified": False,
    "source_csv_modified": False,
    "candidate_v3_modified": False,
    "candidate_v4_modified": False,
    "embeddings_generated": False,
}

AUDIT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(AUDIT_OUTPUT, "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 70)
print(f"Checks passed: {passed}/{len(checks)}")
print(f"Checks failed: {failed}")
print(f"Audit saved: {AUDIT_OUTPUT}")

if failed == 0:
    print("\nGENERALQA CANDIDATE V4 INTEGRITY AUDIT: PASS")
else:
    print("\nGENERALQA CANDIDATE V4 INTEGRITY AUDIT: FAIL")
    raise SystemExit(1)