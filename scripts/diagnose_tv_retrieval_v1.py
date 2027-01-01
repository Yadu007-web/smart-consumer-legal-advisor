
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KB_PATH = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

RESULT_PATH = (
    ROOT / "data/knowledge_base/evaluation/"
    "retrieval_to_generation_v1/"
    "retrieval_to_generation_result_v1.json"
)


def collect_records(obj):
    found = []

    if isinstance(obj, dict):
        if "chunk_id" in obj:
            found.append(obj)

        for value in obj.values():
            found.extend(collect_records(value))

    elif isinstance(obj, list):
        for item in obj:
            found.extend(collect_records(item))

    return found


def main():
    with open(KB_PATH, "r", encoding="utf-8") as f:
        kb = json.load(f)

    with open(RESULT_PATH, "r", encoding="utf-8") as f:
        result = json.load(f)

    records = collect_records(kb)

    print("=" * 75)
    print("SECTION 2 AND SECTION 39 CHUNK INSPECTION")
    print("=" * 75)

    print("\n[1] SECTION 2 DEFINITIONS")

    for item in records:
        chunk_id = item.get("chunk_id", "")

        if chunk_id.startswith("CPA_2019_S002_"):
            text = item.get("text", "")

            print("\nID:", chunk_id)
            print("Text:", text[:900].replace("\n", " "))

    print("\n[2] SECTION 39 CHUNKS")

    for item in records:
        chunk_id = item.get("chunk_id", "")

        if chunk_id.startswith("CPA_2019_S039_"):
            print("\nID:", chunk_id)
            print("Text:", item.get("text", "")[:1000].replace("\n", " "))

    print("\n[3] RETRIEVAL CUTOFF")

    retrieval = result.get("retrieval", {})
    faiss_ids = retrieval.get("faiss_candidate_ids", [])
    reranked = retrieval.get("all_reranked_candidates", [])

    for target in [
        "CPA_2019_S039_C01",
        "CPA_2019_S039_C02",
        "CPA_2019_S039_C03",
        "CPA_2019_S039_C04",
    ]:
        faiss_rank = (
            faiss_ids.index(target) + 1
            if target in faiss_ids else None
        )

        rerank_rank = next(
            (
                i + 1
                for i, item in enumerate(reranked)
                if item.get("chunk_id") == target
            ),
            None
        )

        print(
            target,
            "| FAISS rank:", faiss_rank,
            "| CrossEncoder rank:", rerank_rank
        )

    print("\n" + "=" * 75)
    print("INSPECTION COMPLETE")
    print("=" * 75)


if __name__ == "__main__":
    main()
