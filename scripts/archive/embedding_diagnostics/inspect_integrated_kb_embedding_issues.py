import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KB_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_v1.json"
)

AUDIT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "integrated_kb_embedding_readiness_audit_v1.json"
)


def main():
    with open(KB_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    with open(AUDIT_FILE, "r", encoding="utf-8") as f:
        audit = json.load(f)

    issue_ids = set()

    for item in audit["over_limit_details"]:
        issue_ids.add(item["chunk_id"])

    for item in audit["short_chunk_details"]:
        issue_ids.add(item["chunk_id"])

    print("=" * 80)
    print("EMBEDDING ISSUE CONTENT INSPECTION")
    print("=" * 80)

    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")

        if chunk_id not in issue_ids:
            continue

        print("\n" + "=" * 80)
        print("CHUNK ID:", chunk_id)
        print("CHUNK TYPE:", chunk.get("chunk_type"))
        print("SOURCE:", chunk.get("source_document"))
        print("SOURCE VERSION:", chunk.get("source_version"))
        print("=" * 80)

        metadata = chunk.get("generalqa_metadata")

        if metadata:
            print("SOURCE ENTRY:", metadata.get("source_entry_id"))
            print("QUESTION:", metadata.get("question"))

        print("\nCOMPLETE TEXT:\n")
        print(chunk["text"])

        print("\nEND OF CHUNK")

    print("\n" + "=" * 80)
    print("INSPECTION COMPLETE")
    print("No files modified.")
    print("=" * 80)


if __name__ == "__main__":
    main()