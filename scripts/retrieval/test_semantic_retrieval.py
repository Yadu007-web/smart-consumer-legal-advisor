import json
from pathlib import Path

from sentence_transformers import SentenceTransformer, util


def find_project_root():
    """Find the project root regardless of this script's location."""

    current = Path(__file__).resolve()

    for parent in current.parents:
        chunks_dir = (
            parent / "data" / "knowledge_base" / "chunks"
        )

        if chunks_dir.exists():
            return parent

    raise FileNotFoundError(
        "Could not locate the project root."
    )


ROOT = find_project_root()

KB_FILE = (
    ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "all_legal_chunks_rule_8_integrated.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5

TEST_QUERIES = [
    "I purchased a mobile phone online but received a defective product. "
    "The seller refuses to replace it or provide a refund.",

    "An e-commerce company is refusing to accept my return request "
    "and is not giving me a refund.",

    "A shopkeeper charged me more than the maximum retail price "
    "printed on the product.",

    "A company denied my warranty claim even though my product "
    "is still under warranty.",

    "I want to file a consumer complaint against a seller "
    "for providing defective goods.",
]


def load_knowledge_base():
    if not KB_FILE.exists():
        raise FileNotFoundError(
            f"Knowledge base not found: {KB_FILE}"
        )

    with open(KB_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError(
            "Knowledge base must contain a JSON list."
        )

    valid_chunks = [
        chunk for chunk in chunks
        if isinstance(chunk, dict)
        and isinstance(chunk.get("text"), str)
        and chunk["text"].strip()
    ]

    print("Knowledge base loaded successfully.")
    print("Total chunks:", len(chunks))
    print("Valid text chunks:", len(valid_chunks))

    return valid_chunks


def main():
    print("=" * 65)
    print("SEMANTIC RETRIEVAL TEST")
    print("=" * 65)

    print("\nProject root:", ROOT)
    print("Knowledge base:", KB_FILE)

    chunks = load_knowledge_base()

    print("\nLoading embedding model...")
    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("Model loaded successfully.")

    documents = [
        chunk["text"] for chunk in chunks
    ]

    print("\nGenerating knowledge base embeddings...")

    document_embeddings = model.encode(
        documents,
        convert_to_tensor=True,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print("Knowledge base embeddings generated.")

    print("\nStarting retrieval tests...")

    for query_number, query in enumerate(
        TEST_QUERIES, start=1
    ):
        print("\n" + "=" * 65)
        print(f"QUERY {query_number}")
        print("=" * 65)

        print("Consumer query:", query)

        query_embedding = model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        scores = util.cos_sim(
            query_embedding,
            document_embeddings
        )[0]

        top_results = scores.topk(
            min(TOP_K, len(chunks))
        )

        print("\nTOP MATCHING LEGAL CHUNKS")
        print("-" * 65)

        for rank, (index, score) in enumerate(
            zip(
                top_results.indices.tolist(),
                top_results.values.tolist()
            ),
            start=1
        ):
            chunk = chunks[index]

            title = (
                chunk.get("section_title")
                or chunk.get("rule_title")
                or chunk.get("title")
                or "No title available"
            )

            print(f"\nRank: {rank}")
            print("Similarity:", round(score, 4))
            print("Chunk ID:", chunk.get("chunk_id"))
            print("Chunk type:", chunk.get("chunk_type"))
            print("Title:", title)

            snippet = chunk["text"][:500]

            print("Text:", snippet)

            if len(chunk["text"]) > 500:
                print("...")

    print("\n" + "=" * 65)
    print("SEMANTIC RETRIEVAL TEST COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()