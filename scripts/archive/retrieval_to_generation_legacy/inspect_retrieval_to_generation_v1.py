import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULT_PATH = (
    ROOT
    / "data/knowledge_base/evaluation/retrieval_to_generation_v1/"
    / "retrieval_to_generation_result_v1.json"
)

def find_key(obj, possible_keys):
    if isinstance(obj, dict):
        for key in possible_keys:
            if key in obj:
                return obj[key]

        for value in obj.values():
            result = find_key(value, possible_keys)
            if result is not None:
                return result

    elif isinstance(obj, list):
        for item in obj:
            result = find_key(item, possible_keys)
            if result is not None:
                return result

    return None


def main():
    if not RESULT_PATH.exists():
        raise FileNotFoundError(
            f"Result file not found: {RESULT_PATH}"
        )

    with open(RESULT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 75)
    print("RETRIEVAL-TO-GENERATION V1 — EVIDENCE INSPECTION")
    print("=" * 75)

    print("\nTop-level JSON keys:")
    if isinstance(data, dict):
        for key in data:
            print("-", key)

    selected = find_key(
        data,
        [
            "selected_evidence",
            "selected_chunks",
            "selected_records",
            "evidence"
        ]
    )

    if selected is None:
        print("\nCould not automatically locate selected evidence.")
        print("\nJSON structure:")
        print(json.dumps(data, indent=2, ensure_ascii=False)[:12000])
        return

    if isinstance(selected, dict):
        selected = list(selected.values())

    if not isinstance(selected, list):
        print("\nSelected evidence has unexpected format:")
        print(type(selected))
        print(str(selected)[:5000])
        return

    print(f"\nSelected evidence records: {len(selected)}")

    for i, item in enumerate(selected, 1):
        print("\n" + "=" * 75)
        print(f"EVIDENCE {i}")
        print("=" * 75)

        if isinstance(item, dict):
            print("Chunk ID:", item.get("chunk_id", "NOT FOUND"))
            print("Source type:", item.get("source_type", "NOT FOUND"))
            print("Candidate type:", item.get("candidate_type", "NOT FOUND"))
            print("CrossEncoder score:", item.get("cross_encoder_score", "NOT FOUND"))

            metadata = item.get("metadata", {})
            print("\nMetadata:")
            print(json.dumps(metadata, indent=2, ensure_ascii=False))

            print("\nTEXT:")
            print(
                item.get("text")
                or item.get("chunk_text")
                or item.get("content")
                or "TEXT FIELD NOT FOUND"
            )
        else:
            print(str(item))

    print("\n" + "=" * 75)
    print("INSPECTION COMPLETE")
    print("=" * 75)


if __name__ == "__main__":
    main()