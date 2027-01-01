import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

MASTER_FILE = ROOT / "data/knowledge_base/chunks/all_legal_chunks_rule_8_cdrc_integrated.json"

GENERALQA_FILE = ROOT / "data/knowledge_base/chunks/generalqa_candidate/generalqa_chunks_candidate_v4.json"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def inspect_master(data):
    print("\n" + "=" * 70)
    print("MASTER KB INSPECTION")
    print("=" * 70)

    print("Container type:", type(data).__name__)

    chunks = data if isinstance(data, list) else data.get("chunks", [])

    print("Chunk count:", len(chunks))

    if chunks:
        print("\nFirst chunk keys:")
        print(list(chunks[0].keys()))

        print("\nFirst chunk sample:")
        print(json.dumps(chunks[0], indent=2, ensure_ascii=False)[:2500])

        ids = [
            c.get("chunk_id")
            for c in chunks
            if isinstance(c, dict)
        ]

        print("\nUnique chunk IDs:", len(set(ids)))
        print("Missing chunk IDs:", sum(x is None for x in ids))

        print("\nChunk types:")
        print(Counter(c.get("chunk_type", "MISSING") for c in chunks))


def inspect_generalqa(data):
    print("\n" + "=" * 70)
    print("GENERALQA CANDIDATE V4 INSPECTION")
    print("=" * 70)

    print("Container type:", type(data).__name__)

    chunks = data.get("chunks", []) if isinstance(data, dict) else data

    print("Chunk count:", len(chunks))

    if isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))

    if chunks:
        print("\nFirst chunk keys:")
        print(list(chunks[0].keys()))

        print("\nFirst chunk sample:")
        print(json.dumps(chunks[0], indent=2, ensure_ascii=False)[:3000])

        ids = [
            c.get("id")
            for c in chunks
            if isinstance(c, dict)
        ]

        print("\nUnique GeneralQA IDs:", len(set(ids)))
        print("Missing GeneralQA IDs:", sum(x is None for x in ids))

        print("\nSource types:")
        print(Counter(
            c.get("metadata", {}).get("source_type", "MISSING")
            for c in chunks
        ))


def main():
    print("GENERALQA MASTER INTEGRATION COMPATIBILITY")
    print("=" * 70)

    master = load_json(MASTER_FILE)
    generalqa = load_json(GENERALQA_FILE)

    inspect_master(master)
    inspect_generalqa(generalqa)

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETE")
    print("=" * 70)

    print("No files were modified.")


if __name__ == "__main__":
    main()