import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_FILE = (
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

TARGETS = {
    "CPA_2019_S021",
    "CPA_2019_S047",
    "CPA_2019_S065",
    "CPA_2019_S102",
    "ECOM_2020_R03"
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():

    print("=" * 75)
    print("INDEPENDENT EMBEDDING SPLIT INTEGRITY AUDIT")
    print("=" * 75)

    original = load_json(ORIGINAL_FILE)
    derived = load_json(OUTPUT_FILE)
    preparation_audit = load_json(AUDIT_FILE)

    original_map = {
        item["chunk_id"]: item
        for item in original
    }

    derived_map = {
        item["chunk_id"]: item
        for item in derived
    }

    checks = []

    def check(name, condition):
        checks.append({
            "check": name,
            "status": "PASS" if condition else "FAIL"
        })
        print(
            f"{name}: {'PASS' if condition else 'FAIL'}"
        )

    print("\n[1] Dataset counts")

    print("Original:", len(original))
    print("Derived:", len(derived))

    check(
        "Expected original count",
        len(original) == 347
    )

    check(
        "Expected derived count",
        len(derived) == 389
    )

    print("\n[2] Unique identifiers")

    derived_ids = [
        item["chunk_id"]
        for item in derived
    ]

    check(
        "No duplicate derived IDs",
        len(derived_ids) == len(set(derived_ids))
    )

    print("\n[3] Original chunk preservation")

    for chunk_id, parent in original_map.items():

        if chunk_id not in TARGETS:

            child = derived_map.get(chunk_id)

            check(
                f"Unsplit chunk preserved: {chunk_id}",
                child == parent
            )

        else:

            check(
                f"Original parent replaced: {chunk_id}",
                chunk_id not in derived_map
            )

    print("\n[4] Parent-child integrity")

    total_children = 0

    for parent_id in sorted(TARGETS):

        parent = original_map[parent_id]

        children = [
            item for item in derived
            if item.get("parent_chunk_id") == parent_id
        ]

        children.sort(
            key=lambda x: x["embedding_chunk_index"]
        )

        total_children += len(children)

        check(
            f"Children exist: {parent_id}",
            len(children) > 0
        )

        check(
            f"Child count metadata: {parent_id}",
            all(
                item.get("embedding_chunk_count") == len(children)
                for item in children
            )
        )

        check(
            f"Sequential child indexes: {parent_id}",
            [
                item["embedding_chunk_index"]
                for item in children
            ] == list(range(1, len(children) + 1))
        )

        check(
            f"Parent references: {parent_id}",
            all(
                item.get("parent_chunk_id") == parent_id
                for item in children
            )
        )

        reconstructed = "".join(
            item["text"]
            for item in children
        )

        check(
            f"Exact text reconstruction: {parent_id}",
            reconstructed == parent["text"]
        )

        # Verify source metadata was inherited.
        metadata_fields = [
            "chunk_type",
            "section_number",
            "section_title",
            "chapter",
            "chapter_title",
            "source_document",
            "source_version",
            "source_pages"
        ]

        metadata_ok = all(
            item.get(field) == parent.get(field)
            for item in children
            for field in metadata_fields
        )

        check(
            f"Source metadata preserved: {parent_id}",
            metadata_ok
        )

    check(
        "Expected total child count",
        total_children == 47
    )

    print("\n[5] Derived dataset structure")

    check(
        "All derived chunks have text",
        all(
            isinstance(item.get("text"), str)
            and item["text"].strip()
            for item in derived
        )
    )

    check(
        "All derived chunks have IDs",
        all(
            item.get("chunk_id")
            for item in derived
        )
    )

    check(
        "All child chunks have legal parent references",
        all(
            item.get("parent_chunk_id") in TARGETS
            for item in derived
            if item.get("parent_chunk_id")
        )
    )

    check(
        "Preparation audit reports PASS",
        preparation_audit.get("status") == "PASS"
    )

    print("\n[6] Final result")

    passed = sum(
        item["status"] == "PASS"
        for item in checks
    )

    failed = sum(
        item["status"] == "FAIL"
        for item in checks
    )

    print("Checks passed:", passed)
    print("Checks failed:", failed)

    print("\n" + "=" * 75)

    if failed == 0:
        print("INDEPENDENT AUDIT: PASS")
    else:
        print("INDEPENDENT AUDIT: FAILED")

    print("=" * 75)

    report = {
        "audit_name": "Independent Embedding Split Integrity Audit",
        "version": "v1",
        "status": "PASS" if failed == 0 else "FAIL",
        "original_chunk_count": len(original),
        "derived_chunk_count": len(derived),
        "child_chunk_count": total_children,
        "checks_passed": passed,
        "checks_failed": failed,
        "checks": checks
    }

    report_file = (
        ROOT / "data/knowledge_base/chunks/integrated/"
        "integrated_kb_embedding_independent_audit_v1.json"
    )

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\nAudit report:", report_file)


if __name__ == "__main__":
    main()