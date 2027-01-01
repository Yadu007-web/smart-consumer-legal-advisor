import json
from pathlib import Path

from sentence_transformers import SentenceTransformer, util


def find_project_root():
    current = Path(__file__).resolve()

    for parent in current.parents:
        if (
            parent / "data" / "knowledge_base" / "chunks"
        ).exists():
            return parent

    raise FileNotFoundError("Project root not found.")


ROOT = find_project_root()

KB_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "all_legal_chunks_rule_8_integrated.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

# Expected relevant chunk IDs for each evaluation query.
# These are initial human-labelled relevance judgments.
TEST_CASES = [
    {
        "query": (
            "I purchased a mobile phone online but received "
            "a defective product. The seller refuses to replace "
            "it or provide a refund."
        ),
        "relevant_ids": [
            "ECOM_2020_R06_C03",
            "CPA_2019_S039_C01",
            "CPA_2019_S002_D047_C09",
        ],
    },
    {
        "query": (
            "An e-commerce company is refusing to accept "
            "my return request and is not giving me a refund."
        ),
        "relevant_ids": [
            "ECOM_2020_R06_C03",
            "ECOM_2020_R07_C06",
            "CPA_2019_S002_D047_C09",
        ],
    },
    {
        "query": (
            "A shopkeeper charged me more than the maximum "
            "retail price printed on the product."
        ),
        "relevant_ids": [
            "CPA_2019_S002_D006_C02",
        ],
    },
    {
        "query": (
            "A company denied my warranty claim even though "
            "my product is still under warranty."
        ),
        "relevant_ids": [
            "CPA_2019_S084",
            "CPA_2019_S086",
            "CPA_2019_S083",
        ],
    },
    {
        "query": (
            "I want to file a consumer complaint against "
            "a seller for providing defective goods."
        ),
        "relevant_ids": [
            "CPA_2019_S002_D006_C01",
            "CPA_2019_S039_C01",
            "CPA_2019_S035",
        ],
    },
]


def load_chunks():
    with open(KB_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("Knowledge base must be a JSON list.")

    chunks = [
        chunk for chunk in chunks
        if isinstance(chunk, dict)
        and chunk.get("chunk_id")
        and isinstance(chunk.get("text"), str)
        and chunk["text"].strip()
    ]

    print("Valid knowledge base chunks:", len(chunks))

    return chunks


def precision_at_k(retrieved, relevant):
    return len(set(retrieved[:TOP_K]) & relevant) / TOP_K


def recall_at_k(retrieved, relevant):
    if not relevant:
        return 0.0

    return len(set(retrieved[:TOP_K]) & relevant) / len(relevant)


def reciprocal_rank(retrieved, relevant):
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1 / rank

    return 0.0


def main():
    print("=" * 65)
    print("SEMANTIC RETRIEVAL EVALUATION")
    print("=" * 65)

    if not KB_FILE.exists():
        raise FileNotFoundError(KB_FILE)

    chunks = load_chunks()

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    documents = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        documents,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    precision_scores = []
    recall_scores = []
    reciprocal_ranks = []

    for number, test in enumerate(TEST_CASES, start=1):
        query = test["query"]
        relevant = set(test["relevant_ids"])

        query_embedding = model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

        scores = util.cos_sim(
            query_embedding,
            embeddings
        )[0]

        top_results = scores.topk(
            min(TOP_K, len(chunks))
        )

        retrieved = [
            chunks[index]["chunk_id"]
            for index in top_results.indices.tolist()
        ]

        precision = precision_at_k(retrieved, relevant)
        recall = recall_at_k(retrieved, relevant)
        mrr = reciprocal_rank(retrieved, relevant)

        precision_scores.append(precision)
        recall_scores.append(recall)
        reciprocal_ranks.append(mrr)

        print("\n" + "-" * 65)
        print(f"QUERY {number}: {query}")

        print("\nExpected relevant IDs:")
        print(sorted(relevant))

        print("\nRetrieved IDs:")
        for rank, chunk_id in enumerate(retrieved, start=1):
            marker = "RELEVANT" if chunk_id in relevant else ""
            print(f"{rank}. {chunk_id} {marker}")

        print("\nPrecision@5:", round(precision, 4))
        print("Recall@5:", round(recall, 4))
        print("MRR@5:", round(mrr, 4))

    print("\n" + "=" * 65)
    print("OVERALL EVALUATION")
    print("=" * 65)

    print(
        "Mean Precision@5:",
        round(sum(precision_scores) / len(precision_scores), 4)
    )

    print(
        "Mean Recall@5:",
        round(sum(recall_scores) / len(recall_scores), 4)
    )

    print(
        "Mean MRR@5:",
        round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4)
    )

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()