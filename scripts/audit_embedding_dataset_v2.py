import json
import re
from pathlib import Path
from collections import Counter, defaultdict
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

AUDIT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    / "embedding_dataset_v2_independent_audit.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TARGET_LIMIT = 220


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def main():

    print("=" * 75)
    print("EMBEDDING DATASET V2 INDEPENDENT AUDIT")
    print("=" * 75)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    with open(V1_FILE, "r", encoding="utf-8") as f:
        v1 = json.load(f)

    with open(V2_FILE, "r", encoding="utf-8") as f:
        v2 = json.load(f)

    v1_map = {c["chunk_id"]: c for c in v1}
    v2_map = {c["chunk_id"]: c for c in v2}

    checks = {}

    def check(name, condition, details=""):
        checks[name] = {
            "passed": bool(condition),
            "details": details
        }
        print(
            f"{'PASS' if condition else 'FAIL'} | {name}"
            + (f" | {details}" if details else "")
        )

    print("\n[1] Dataset counts")

    eligible = [
        c for c in v2
        if c.get("embedding_eligible") is True
    ]

    ineligible = [
        c for c in v2
        if c.get("embedding_eligible") is False
    ]

    print("V1 records:", len(v1))
    print("V2 records:", len(v2))
    print("Eligible:", len(eligible))
    print("Ineligible:", len(ineligible))

    check(
        "V1 record count preserved",
        len(v1_map) == len(v1)
    )

    check(
        "V2 IDs unique",
        len(v2_map) == len(v2)
    )

    print("\n[2] Original record preservation")

    missing_originals = [
        cid for cid in v1_map
        if cid not in v2_map
    ]

    check(
        "All V1 IDs present in V2",
        not missing_originals,
        f"Missing: {len(missing_originals)}"
    )

    changed_originals = []

    for cid, original in v1_map.items():

        output = v2_map.get(cid)

        if output is None:
            continue

        for key, value in original.items():

            if output.get(key) != value:
                changed_originals.append({
                    "chunk_id": cid,
                    "field": key
                })

    check(
        "Original source fields preserved",
        not changed_originals,
        f"Changed fields: {len(changed_originals)}"
    )

    print("\n[3] Token limit")

    oversized = []

    for chunk in eligible:

        count = len(
            tokenizer(
                chunk["text"],
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )

        if count > TARGET_LIMIT:
            oversized.append({
                "chunk_id": chunk["chunk_id"],
                "tokens": count
            })

    check(
        "All eligible chunks <= 220 tokens",
        not oversized,
        f"Oversized: {len(oversized)}"
    )

    print("\n[4] Newly generated child relationships")

    new_children = [
        c for c in v2
        if "__V2EMB" in c["chunk_id"]
    ]

    children_by_parent = defaultdict(list)

    for child in new_children:
        children_by_parent[
            child.get("parent_chunk_id")
        ].append(child)

    broken_groups = []

    for parent_id, children in children_by_parent.items():

        parent = v2_map.get(parent_id)

        if parent is None:
            broken_groups.append(parent_id)
            continue

        ordered = sorted(
            children,
            key=lambda c: c.get("embedding_chunk_index", 0)
        )

        expected_count = len(ordered)

        indexes = [
            c.get("embedding_chunk_index")
            for c in ordered
        ]

        declared_counts = {
            c.get("embedding_chunk_count")
            for c in ordered
        }

        if (
            indexes != list(range(1, expected_count + 1))
            or declared_counts != {expected_count}
        ):
            broken_groups.append(parent_id)

    check(
        "New child-parent links valid",
        not broken_groups,
        f"Broken groups: {len(broken_groups)}"
    )

    print("\n[5] New split text coverage")

    coverage_failures = []

    for parent_id, children in children_by_parent.items():

        parent = v2_map.get(parent_id)

        if parent is None:
            continue

        ordered = sorted(
            children,
            key=lambda c: c.get("embedding_chunk_index", 0)
        )

        combined = " ".join(
            child["text"] for child in ordered
        )

        if normalize(combined) != normalize(parent["text"]):
            coverage_failures.append(parent_id)

    check(
        "New split text fully preserved",
        not coverage_failures,
        f"Coverage failures: {len(coverage_failures)}"
    )

    print("\n[6] Existing parent-child relationships")

    original_children = [
        c for c in v1
        if c.get("parent_chunk_id")
    ]

    existing_parent_ids = {
        c.get("parent_chunk_id")
        for c in original_children
    }

    missing_existing_parents = [
        pid for pid in existing_parent_ids
        if pid not in v1_map
    ]

    changed_parent_links = []

    for child in original_children:

        output = v2_map.get(child["chunk_id"])

        if output is None:
            continue

        if (
            output.get("parent_chunk_id")
            != child.get("parent_chunk_id")
        ):
            changed_parent_links.append(child["chunk_id"])

    check(
        "Existing child links preserved",
        not changed_parent_links,
        f"Changed links: {len(changed_parent_links)}"
    )

    check(
        "Existing parent records available",
        not missing_existing_parents,
        f"Missing parent records: {len(missing_existing_parents)}"
    )

    print("\n[7] Embedding eligibility consistency")

    newly_split_parent_ids = set(children_by_parent.keys())

    incorrectly_eligible = [
        cid for cid in newly_split_parent_ids
        if v2_map.get(cid, {}).get("embedding_eligible") is not False
    ]

    check(
        "Newly split parents excluded from embedding",
        not incorrectly_eligible,
        f"Incorrect: {len(incorrectly_eligible)}"
    )

    audit = {
        "v1_count": len(v1),
        "v2_count": len(v2),
        "eligible_count": len(eligible),
        "ineligible_count": len(ineligible),
        "new_child_count": len(new_children),
        "new_split_parent_count": len(newly_split_parent_ids),
        "existing_children_in_v1": len(original_children),
        "missing_existing_parent_ids": missing_existing_parents,
        "oversized_eligible_chunks": oversized,
        "changed_original_fields": changed_originals,
        "broken_new_child_groups": broken_groups,
        "text_coverage_failures": coverage_failures,
        "changed_existing_parent_links": changed_parent_links,
        "incorrectly_eligible_parents": incorrectly_eligible,
        "checks": checks,
        "passed": all(x["passed"] for x in checks.values())
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 75)
    print("INDEPENDENT AUDIT SUMMARY")
    print("=" * 75)

    print("Checks passed:", sum(x["passed"] for x in checks.values()))
    print("Checks failed:", sum(not x["passed"] for x in checks.values()))
    print("Overall:", "PASS" if audit["passed"] else "REVIEW REQUIRED")

    print("\nAudit saved:", AUDIT_FILE)


if __name__ == "__main__":
    main()