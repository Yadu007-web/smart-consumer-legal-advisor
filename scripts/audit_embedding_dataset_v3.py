import json
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

V1 = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_embedding_v1.json"
V2 = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_embedding_v2.json"
V3 = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_embedding_v3.json"
SOURCE = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_v1.json"
AUDIT = ROOT / "data/knowledge_base/chunks/integrated/embedding_dataset_v3_independent_audit.json"

TARGET = 220
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RESTORED_PARENTS = [
    "CPA_2019_S021",
    "CPA_2019_S047",
    "CPA_2019_S065",
    "CPA_2019_S102",
    "ECOM_2020_R03",
]


def main():

    print("=" * 75)
    print("EMBEDDING DATASET V3 INDEPENDENT AUDIT")
    print("=" * 75)

    with open(V1, encoding="utf-8") as f:
        v1 = json.load(f)

    with open(V2, encoding="utf-8") as f:
        v2 = json.load(f)

    with open(V3, encoding="utf-8") as f:
        v3 = json.load(f)

    with open(SOURCE, encoding="utf-8") as f:
        source = json.load(f)

    maps = [
        {c["chunk_id"]: c for c in data}
        for data in [v1, v2, v3, source]
    ]

    v1_map, v2_map, v3_map, source_map = maps

    checks = {}

    def check(name, passed, details=""):
        checks[name] = bool(passed)
        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
            + (f" | {details}" if details else "")
        )

    print("\n[1] Dataset integrity")

    check("V1 IDs unique", len(v1_map) == len(v1))
    check("V2 IDs unique", len(v2_map) == len(v2))
    check("V3 IDs unique", len(v3_map) == len(v3))

    check(
        "All V1 records retained",
        set(v1_map).issubset(v3_map)
    )

    check(
        "All V2 records retained",
        set(v2_map).issubset(v3_map)
    )

    print("\n[2] Original metadata preservation")

    metadata_failures = []

    for cid, original in v1_map.items():

        output = v3_map[cid]

        for key, value in original.items():

            if cid == "CPA_2019_S065__EMB03" and key in [
                "embedding_chunk_count",
                "embedding_chunking_strategy"
            ]:
                continue

            if output.get(key) != value:
                metadata_failures.append((cid, key))

    check(
        "V1 metadata preserved",
        not metadata_failures,
        f"Differences: {len(metadata_failures)}"
    )

    restored_metadata = (
        v3_map["CPA_2019_S065__EMB03"].get("embedding_chunk_count") == 4
        and
        v3_map["CPA_2019_S065__EMB03"].get(
            "embedding_chunking_strategy"
        ) == "legal_boundary_split_v1"
    )

    check("Previously overwritten metadata restored", restored_metadata)

    print("\n[3] Restored source parents")

    parent_failures = []

    for cid in RESTORED_PARENTS:

        if cid not in source_map or cid not in v3_map:
            parent_failures.append(cid)
            continue

        original = source_map[cid]
        restored = v3_map[cid]

        for key, value in original.items():

            if restored.get(key) != value:
                parent_failures.append(f"{cid}:{key}")

    check(
        "Five source parents restored exactly",
        not parent_failures,
        f"Differences: {len(parent_failures)}"
    )

    check(
        "Restored parents excluded from embedding",
        all(
            v3_map[cid].get("embedding_eligible") is False
            for cid in RESTORED_PARENTS
        )
    )

    print("\n[4] Parent-child integrity")

    groups = defaultdict(list)

    for chunk in v3:
        if chunk.get("parent_chunk_id"):
            groups[chunk["parent_chunk_id"]].append(chunk)

    missing_parents = [
        pid for pid in groups
        if pid not in v3_map
    ]

    check(
        "All parent references resolve",
        not missing_parents,
        f"Missing: {len(missing_parents)}"
    )

    print("\n[5] Embedding token limits")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    eligible = [
        c for c in v3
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

        if count > TARGET:
            oversized.append((chunk["chunk_id"], count))

        if chunk.get("token_count") != count:
            oversized.append(
                (chunk["chunk_id"], "Stored token count mismatch")
            )

    check(
        "All eligible chunks <= 220 tokens",
        not oversized,
        f"Issues: {len(oversized)}"
    )

    print("\n[6] Embedding eligibility")

    ineligible_parents = [
        c["chunk_id"]
        for c in v3
        if c.get("embedding_eligible") is False
        and c.get("parent_chunk_id") is None
    ]

    print("Eligible chunks:", len(eligible))
    print("Ineligible root records:", len(ineligible_parents))

    check(
        "No missing eligibility flags",
        all(
            isinstance(c.get("embedding_eligible"), bool)
            for c in v3
        )
    )

    print("\n[7] New child metadata")

    new_children = [
        c for c in v3
        if "__V2EMB" in c["chunk_id"]
    ]

    new_child_failures = []

    for child in new_children:

        if not child.get("parent_chunk_id"):
            new_child_failures.append(child["chunk_id"])

        if child.get("embedding_eligible") is not True:
            new_child_failures.append(child["chunk_id"])

        if child.get("embedding_source_chunk_id") != child.get(
            "parent_chunk_id"
        ):
            new_child_failures.append(child["chunk_id"])

    check(
        "New child metadata valid",
        not new_child_failures,
        f"Issues: {len(new_child_failures)}"
    )

    audit = {
        "v1_count": len(v1),
        "v2_count": len(v2),
        "v3_count": len(v3),
        "eligible_count": len(eligible),
        "parent_group_count": len(groups),
        "new_child_count": len(new_children),
        "metadata_failures": metadata_failures,
        "restored_parent_failures": parent_failures,
        "missing_parent_ids": missing_parents,
        "token_failures": oversized,
        "new_child_failures": new_child_failures,
        "checks": checks,
        "overall": "PASS" if all(checks.values()) else "REVIEW_REQUIRED"
    }

    with open(AUDIT, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 75)
    print("FINAL AUDIT SUMMARY")
    print("=" * 75)

    print("Passed:", sum(checks.values()))
    print("Failed:", sum(not x for x in checks.values()))
    print("Overall:", audit["overall"])
    print("Audit:", AUDIT)


if __name__ == "__main__":
    main()