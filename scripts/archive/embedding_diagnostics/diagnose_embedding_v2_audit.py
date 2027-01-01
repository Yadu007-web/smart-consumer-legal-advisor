import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

V1_FILE = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_embedding_v1.json"
V2_FILE = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_embedding_v2.json"
AUDIT_FILE = ROOT / "data/knowledge_base/chunks/integrated/embedding_dataset_v2_independent_audit.json"


def main():

    with open(V1_FILE, "r", encoding="utf-8") as f:
        v1 = json.load(f)

    with open(V2_FILE, "r", encoding="utf-8") as f:
        v2 = json.load(f)

    with open(AUDIT_FILE, "r", encoding="utf-8") as f:
        audit = json.load(f)

    v1_map = {c["chunk_id"]: c for c in v1}
    v2_map = {c["chunk_id"]: c for c in v2}

    print("=" * 75)
    print("EMBEDDING V2 FAILURE DIAGNOSTICS")
    print("=" * 75)

    print("\n[1] ORIGINAL FIELD CHANGES")

    for item in audit["changed_original_fields"]:

        cid = item["chunk_id"]
        field = item["field"]

        print(f"\nChunk: {cid}")
        print(f"Field: {field}")
        print("V1 value:", repr(v1_map[cid].get(field)))
        print("V2 value:", repr(v2_map[cid].get(field)))

    print("\n[2] MISSING EXISTING PARENT RECORDS")

    missing = set(audit["missing_existing_parent_ids"])

    for parent_id in sorted(missing):

        print(f"\nMissing parent ID: {parent_id}")

        children = [
            c for c in v1
            if c.get("parent_chunk_id") == parent_id
        ]

        print("Number of children:", len(children))

        for child in children:

            print({
                "chunk_id": child["chunk_id"],
                "parent_chunk_id": child.get("parent_chunk_id"),
                "embedding_chunk_index": child.get("embedding_chunk_index"),
                "embedding_chunk_count": child.get("embedding_chunk_count"),
                "embedding_chunking_strategy": child.get(
                    "embedding_chunking_strategy"
                ),
                "text_preview": child.get("text", "")[:250]
            })

    print("\n[3] EXISTING CHILD PARENT DISTRIBUTION")

    parent_counts = {}

    for chunk in v1:

        parent_id = chunk.get("parent_chunk_id")

        if parent_id:
            parent_counts[parent_id] = (
                parent_counts.get(parent_id, 0) + 1
            )

    for parent_id, count in sorted(parent_counts.items()):

        print(
            f"{parent_id}: {count} children | "
            f"Parent record exists in V1: {parent_id in v1_map}"
        )

    print("\nDiagnostics completed. No files modified.")


if __name__ == "__main__":
    main()