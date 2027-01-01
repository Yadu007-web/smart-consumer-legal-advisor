import json
import re
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

V1_FILE = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_embedding_v1.json"
V3_FILE = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_embedding_v3.json"
SOURCE_FILE = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_v1.json"

AUDIT_FILE = ROOT / "data/knowledge_base/chunks/integrated/embedding_text_reconstruction_audit.json"


def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


def main():

    print("=" * 75)
    print("EMBEDDING TEXT RECONSTRUCTION AUDIT")
    print("=" * 75)

    with open(V1_FILE, encoding="utf-8") as f:
        v1 = json.load(f)

    with open(V3_FILE, encoding="utf-8") as f:
        v3 = json.load(f)

    with open(SOURCE_FILE, encoding="utf-8") as f:
        source = json.load(f)

    v1_map = {c["chunk_id"]: c for c in v1}
    v3_map = {c["chunk_id"]: c for c in v3}
    source_map = {c["chunk_id"]: c for c in source}

    groups = defaultdict(list)

    for chunk in v3:
        parent_id = chunk.get("parent_chunk_id")
        if parent_id:
            groups[parent_id].append(chunk)

    print("\n[1] Parent-child text reconstruction")

    reconstruction_results = []

    for parent_id, children in groups.items():

        parent = v3_map.get(parent_id)

        if not parent:
            reconstruction_results.append({
                "parent_id": parent_id,
                "status": "MISSING_PARENT"
            })
            continue

        children.sort(
            key=lambda c: (
                c.get("embedding_chunk_index", 0),
                c["chunk_id"]
            )
        )

        reconstructed = " ".join(
            child.get("text", "") for child in children
        )

        expected = normalize(parent.get("text", ""))
        actual = normalize(reconstructed)

        passed = expected == actual

        reconstruction_results.append({
            "parent_id": parent_id,
            "child_count": len(children),
            "status": "PASS" if passed else "TEXT_MISMATCH",
            "expected_length": len(expected),
            "reconstructed_length": len(actual)
        })

        print(
            f"{'PASS' if passed else 'FAIL'} | {parent_id}"
            f" | Children: {len(children)}"
        )

    reconstruction_failures = [
        r for r in reconstruction_results
        if r["status"] != "PASS"
    ]

    print("\n[2] GeneralQA source preservation")

    generalqa_failures = []

    for cid, original in v1_map.items():

        if original.get("chunk_type") != "general_qa":
            continue

        current = v3_map.get(cid)

        if not current:
            generalqa_failures.append({
                "chunk_id": cid,
                "issue": "Missing from V3"
            })
            continue

        for field in [
            "text",
            "generalqa_metadata",
            "chunk_type"
        ]:
            if current.get(field) != original.get(field):
                generalqa_failures.append({
                    "chunk_id": cid,
                    "field": field
                })

    print("GeneralQA records checked:", sum(
        1 for c in v1 if c.get("chunk_type") == "general_qa"
    ))
    print("GeneralQA preservation failures:", len(generalqa_failures))

    print("\n[3] Original source text preservation")

    source_failures = []

    for cid, original in source_map.items():

        if cid not in v3_map:
            source_failures.append({
                "chunk_id": cid,
                "issue": "Missing original source record"
            })
            continue

        # Parent records must retain their original text.
        if v3_map[cid].get("text") != original.get("text"):
            source_failures.append({
                "chunk_id": cid,
                "issue": "Original source text changed"
            })

    print("Original source records checked:", len(source_map))
    print("Source text failures:", len(source_failures))

    print("\n[4] Child ordering and numbering")

    numbering_failures = []

    for parent_id, children in groups.items():

        children.sort(
            key=lambda c: c.get("embedding_chunk_index", 0)
        )

        indices = [
            c.get("embedding_chunk_index")
            for c in children
        ]

        counts = {
            c.get("embedding_chunk_count")
            for c in children
        }

        expected_indices = list(range(1, len(children) + 1))

        if indices != expected_indices:
            numbering_failures.append({
                "parent_id": parent_id,
                "issue": "Non-consecutive child indices",
                "indices": indices
            })

        if len(counts) != 1 or counts != {len(children)}:
            numbering_failures.append({
                "parent_id": parent_id,
                "issue": "Inconsistent child counts",
                "counts": list(counts),
                "actual_children": len(children)
            })

    print("Parent groups checked:", len(groups))
    print("Numbering failures:", len(numbering_failures))

    checks = {
        "all_parent_text_reconstructed": len(reconstruction_failures) == 0,
        "generalqa_text_and_metadata_preserved": len(generalqa_failures) == 0,
        "original_source_text_preserved": len(source_failures) == 0,
        "child_order_and_numbering_valid": len(numbering_failures) == 0
    }

    audit = {
        "parent_groups_checked": len(groups),
        "reconstruction_results": reconstruction_results,
        "reconstruction_failures": reconstruction_failures,
        "generalqa_failures": generalqa_failures,
        "source_text_failures": source_failures,
        "numbering_failures": numbering_failures,
        "checks": checks,
        "overall": "PASS" if all(checks.values()) else "REVIEW_REQUIRED"
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 75)
    print("FINAL SUMMARY")
    print("=" * 75)

    print("Reconstruction failures:", len(reconstruction_failures))
    print("GeneralQA failures:", len(generalqa_failures))
    print("Source text failures:", len(source_failures))
    print("Numbering failures:", len(numbering_failures))
    print("Overall:", audit["overall"])
    print("Audit saved:", AUDIT_FILE)


if __name__ == "__main__":
    main()