import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULT_PATH = (
    ROOT
    / "data/knowledge_base/evaluation/"
    / "retrieval_to_generation_v2/"
    / "retrieval_to_generation_result_v2.json"
)

with open(RESULT_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)


# ============================================================
# TARGET CHUNKS
# ============================================================

TARGETS = [
    "CPA_2019_S002_D006",
    "CPA_2019_S002_D010",
    "CPA_2019_S002_D011",
    "CPA_2019_S002_D020",
    "CPA_2019_S002_D034",
    "CPA_2019_S002_D035",
    "CPA_2019_S039",
    "CPA_2019_S084",
    "CPA_2019_S085",
    "CPA_2019_S086",
    "CPA_2019_S087",
    "ECOM_2020_R04",
    "ECOM_2020_R06",
    "ECOM_2020_R07",
    "CDRC_2020_R012",
]


def matches_target(chunk_id):

    return any(
        chunk_id.startswith(prefix)
        for prefix in TARGETS
    )


# ============================================================
# FUSED RANKING
# ============================================================

fused = data["retrieval"]["fused_candidates"]

print("=" * 90)
print("TARGET CHUNKS IN FUSED RANKING")
print("=" * 90)

for item in fused:

    chunk_id = item["chunk_id"]

    if not matches_target(chunk_id):
        continue

    print(
        f'Rank: {item["fusion_rank"]:>3} | '
        f'{chunk_id:<45} | '
        f'Score: {item["rrf_score"]:.6f} | '
        f'Queries: {item["retrieval_query_count"]}'
    )


# ============================================================
# COMPLETE RERANKING
# ============================================================

reranked = data["retrieval"]["all_reranked_candidates"]

print("\n")
print("=" * 90)
print("TARGET CHUNKS IN COMPLETE CROSS-ENCODER RANKING")
print("=" * 90)

for item in reranked:

    chunk_id = item["chunk_id"]

    if not matches_target(chunk_id):
        continue

    print(
        f'Rank: {item["rerank_rank"]:>3} | '
        f'{chunk_id:<45} | '
        f'Score: {item["cross_encoder_score"]:.4f}'
    )


# ============================================================
# INSPECT IMPORTANT LEGAL EVIDENCE
# ============================================================

print("\n")
print("=" * 90)
print("IMPORTANT LEGAL CHUNK TEXT")
print("=" * 90)

for item in reranked:

    chunk_id = item["chunk_id"]

    if not matches_target(chunk_id):
        continue

    print("\n" + "-" * 90)

    print("CHUNK:", chunk_id)

    print("CROSS-ENCODER RANK:", item["rerank_rank"])

    print("SCORE:", item["cross_encoder_score"])

    print("TYPE:", item.get("chunk_type"))

    print("\nTEXT:\n")

    print(item.get("text", ""))


# ============================================================
# SELECTED EVIDENCE
# ============================================================

print("\n")
print("=" * 90)
print("ACTUAL SELECTED EVIDENCE")
print("=" * 90)

for item in data["evidence_selection"]["evidence"]:

    print(
        item["evidence_rank"],
        item["chunk_id"],
        item["candidate_type"]
    )


print("\nInspection complete.")