
import json
import csv
import numpy as np

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from sentence_transformers import SentenceTransformer


# ============================================================
# GENERALQA RETRIEVAL EVALUATION V3
#
# Corpus:
#   56 GeneralQA candidate chunks
#   2 E-Commerce Rules chunks
#
# Model:
#   sentence-transformers/all-MiniLM-L6-v2
#
# Metrics:
#   Recall@K
#   Precision@K
#   MRR@K
#   nDCG@K
#
# Does NOT modify:
#   - Master KB
#   - GeneralQA candidate v2
#   - Retrieval testsets v1/v2/v3
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CANDIDATE_FILE = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_chunks_candidate_v2.json"
)

MASTER_FILE = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "all_legal_chunks_rule_8_cdrc_integrated.json"
)

TESTSET_FILE = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "generalqa"
    / "generalqa_retrieval_testset_v3.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "generalqa"
    / "retrieval_v3"
)

EMBEDDING_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "embeddings"
    / "generalqa_retrieval_v3"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K_VALUES = [1, 3, 5, 10]

REQUIRED_ECOMMERCE_IDS = {
    "ECOM_2020_R06_C03",
    "ECOM_2020_R05_C02",
}

EXPECTED_QUERY_COUNT = 20
EXPECTED_CORPUS_COUNT = 58


# ============================================================
# HELPERS
# ============================================================

def fail(message):
    raise RuntimeError(message)


def load_json(path):

    if not path.exists():
        fail(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )


def normalise(vector):

    norms = np.linalg.norm(
        vector,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1e-12

    return vector / norms


# ============================================================
# LOAD RETRIEVAL CORPUS
# ============================================================

def load_corpus():

    candidate_data = load_json(CANDIDATE_FILE)
    master_data = load_json(MASTER_FILE)

    candidate_chunks = (
        candidate_data
        if isinstance(candidate_data, list)
        else candidate_data.get("chunks", [])
    )

    master_chunks = (
        master_data
        if isinstance(master_data, list)
        else master_data.get("chunks", [])
    )

    corpus = {}

    # --------------------------------------------------------
    # GeneralQA candidate chunks
    # --------------------------------------------------------

    for chunk in candidate_chunks:

        metadata = chunk.get("metadata", {})

        if not isinstance(metadata, dict):
            continue

        source_id = metadata.get("source_entry_id")

        text = chunk.get("text", "")

        if not source_id:
            fail("Candidate chunk missing source_entry_id.")

        if not text.strip():
            fail(f"Empty candidate chunk: {source_id}")

        if source_id in corpus:
            fail(f"Duplicate source ID: {source_id}")

        corpus[source_id] = {
            "source_id": source_id,
            "text": text,
            "source_type": "GENERALQA",
        }

    # --------------------------------------------------------
    # Required E-Commerce chunks from master KB
    # --------------------------------------------------------

    found_ecommerce = set()

    for chunk in master_chunks:

        source_id = chunk.get("chunk_id")

        if source_id not in REQUIRED_ECOMMERCE_IDS:
            continue

        text = chunk.get("text", "")

        if not text.strip():
            fail(f"Empty E-Commerce chunk: {source_id}")

        corpus[source_id] = {
            "source_id": source_id,
            "text": text,
            "source_type": "E_COMMERCE_RULE",
        }

        found_ecommerce.add(source_id)

    missing = REQUIRED_ECOMMERCE_IDS - found_ecommerce

    if missing:
        fail(
            "Missing required E-Commerce chunks: "
            + ", ".join(sorted(missing))
        )

    if len(candidate_chunks) != 56:
        fail(
            f"Expected 56 candidate chunks, "
            f"found {len(candidate_chunks)}."
        )

    if len(corpus) != EXPECTED_CORPUS_COUNT:
        fail(
            f"Expected {EXPECTED_CORPUS_COUNT} total chunks, "
            f"found {len(corpus)}."
        )

    return list(corpus.values())


# ============================================================
# VALIDATE TESTSET
# ============================================================

def validate_testset(testset, corpus):

    queries = testset.get("queries", [])

    if testset.get("version") != "v3":
        fail("Expected retrieval testset v3.")

    if len(queries) != EXPECTED_QUERY_COUNT:
        fail(
            f"Expected {EXPECTED_QUERY_COUNT} queries, "
            f"found {len(queries)}."
        )

    corpus_ids = {
        chunk["source_id"]
        for chunk in corpus
    }

    query_ids = set()

    for query in queries:

        query_id = query["query_id"]

        if query_id in query_ids:
            fail(f"Duplicate query ID: {query_id}")

        query_ids.add(query_id)

        expected = (
            query.get("relevant_source_ids", [])
            + query.get("partially_relevant_source_ids", [])
            + query.get("not_relevant_source_ids", [])
        )

        for source_id in expected:

            if source_id not in corpus_ids:
                fail(
                    f"{query_id}: expected source missing "
                    f"from retrieval corpus: {source_id}"
                )

    print("Testset v3 validation: PASS")
    print("Query count:", len(queries))
    print("All expected sources present: PASS")


# ============================================================
# METRIC CALCULATIONS
# ============================================================

def calculate_dcg(relevance_grades):

    dcg = 0.0

    for rank, grade in enumerate(
        relevance_grades,
        start=1
    ):

        dcg += (
            (2 ** grade - 1)
            / np.log2(rank + 1)
        )

    return dcg


def evaluate_query(query, ranked_ids, k):

    relevant = set(
        query["relevant_source_ids"]
    )

    partial = set(
        query["partially_relevant_source_ids"]
    )

    retrieved = ranked_ids[:k]

    relevant_hits = [
        source_id
        for source_id in retrieved
        if source_id in relevant
    ]

    recall = (
        len(relevant_hits) / len(relevant)
        if relevant
        else 0.0
    )

    precision = len(relevant_hits) / k

    reciprocal_rank = 0.0

    for rank, source_id in enumerate(
        ranked_ids[:k],
        start=1
    ):

        if source_id in relevant:

            reciprocal_rank = 1.0 / rank
            break

    # Graded relevance:
    # RELEVANT = 2
    # PARTIALLY_RELEVANT = 1
    # NOT_RELEVANT = 0

    grades = []

    for source_id in retrieved:

        if source_id in relevant:
            grades.append(2)

        elif source_id in partial:
            grades.append(1)

        else:
            grades.append(0)

    ideal_grades = sorted(
        grades,
        reverse=True
    )

    # Ideal ranking is calculated from all
    # expected relevant and partially relevant IDs.

    ideal_all = (
        [2] * len(relevant)
        + [1] * len(partial)
    )

    ideal_all = ideal_all[:k]

    while len(ideal_all) < k:
        ideal_all.append(0)

    dcg = calculate_dcg(grades)

    idcg = calculate_dcg(ideal_all)

    ndcg = (
        dcg / idcg
        if idcg > 0
        else 0.0
    )

    return {
        "recall": recall,
        "precision": precision,
        "mrr": reciprocal_rank,
        "ndcg": ndcg,
        "relevant_hits": len(relevant_hits),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 68)
    print("GENERALQA RETRIEVAL EVALUATION V3")
    print("=" * 68)

    # --------------------------------------------------------
    # 1. Load corpus
    # --------------------------------------------------------

    print("\n[1/7] Loading retrieval corpus...")

    corpus = load_corpus()

    print("GeneralQA chunks: 56")
    print("E-Commerce chunks: 2")
    print("Total retrieval chunks:", len(corpus))

    # --------------------------------------------------------
    # 2. Load testset
    # --------------------------------------------------------

    print("\n[2/7] Loading testset...")

    testset = load_json(TESTSET_FILE)

    validate_testset(
        testset,
        corpus
    )

    queries = testset["queries"]

    # --------------------------------------------------------
    # 3. Load embedding model
    # --------------------------------------------------------

    print("\n[3/7] Loading embedding model...")

    print("Model:", MODEL_NAME)

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded: PASS")

    # --------------------------------------------------------
    # 4. Generate embeddings
    # --------------------------------------------------------

    print("\n[4/7] Generating embeddings...")

    documents = [
        chunk["text"]
        for chunk in corpus
    ]

    query_texts = [
        query["query"]
        for query in queries
    ]

    document_embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=16
    )

    query_embeddings = model.encode(
        query_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=16
    )

    if not np.isfinite(document_embeddings).all():
        fail("Invalid document embedding values.")

    if not np.isfinite(query_embeddings).all():
        fail("Invalid query embedding values.")

    if document_embeddings.shape[0] != 58:
        fail("Document embedding count mismatch.")

    if query_embeddings.shape[0] != 20:
        fail("Query embedding count mismatch.")

    EMBEDDING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        EMBEDDING_DIR / "document_embeddings.npy",
        document_embeddings
    )

    np.save(
        EMBEDDING_DIR / "query_embeddings.npy",
        query_embeddings
    )

    save_json(
        EMBEDDING_DIR / "corpus_metadata.json",
        corpus
    )

    print("Document embeddings:", document_embeddings.shape)
    print("Query embeddings:", query_embeddings.shape)
    print("Embedding generation: PASS")

    # --------------------------------------------------------
    # 5. Calculate similarity and rank
    # --------------------------------------------------------

    print("\n[5/7] Running semantic retrieval...")

    similarity_matrix = (
        query_embeddings @ document_embeddings.T
    )

    corpus_ids = [
        chunk["source_id"]
        for chunk in corpus
    ]

    retrieval_results = []

    rankings = {}

    for query_index, query in enumerate(queries):

        scores = similarity_matrix[query_index]

        ranked_indices = np.argsort(
            scores
        )[::-1]

        ranked_chunks = []

        for rank, index in enumerate(
            ranked_indices,
            start=1
        ):

            chunk = corpus[index]

            ranked_chunks.append({
                "rank": rank,
                "source_id": chunk["source_id"],
                "source_type": chunk["source_type"],
                "similarity_score": round(
                    float(scores[index]),
                    6
                ),
            })

        rankings[query["query_id"]] = [
            item["source_id"]
            for item in ranked_chunks
        ]

        retrieval_results.append({
            "query_id": query["query_id"],
            "query": query["query"],
            "ranked_results": ranked_chunks,
        })

    print("Queries retrieved:", len(retrieval_results))
    print("Retrieval ranking: PASS")

    # --------------------------------------------------------
    # 6. Evaluate metrics
    # --------------------------------------------------------

    print("\n[6/7] Calculating retrieval metrics...")

    metric_summary = {}

    per_query_results = []

    for k in TOP_K_VALUES:

        query_metrics = []

        for query in queries:

            metrics = evaluate_query(
                query,
                rankings[query["query_id"]],
                k
            )

            query_metrics.append(metrics)

            per_query_results.append({
                "query_id": query["query_id"],
                "k": k,
                **metrics,
            })

        metric_summary[f"@{k}"] = {
            "Recall": round(
                float(np.mean([
                    m["recall"]
                    for m in query_metrics
                ])),
                4
            ),
            "Precision": round(
                float(np.mean([
                    m["precision"]
                    for m in query_metrics
                ])),
                4
            ),
            "MRR": round(
                float(np.mean([
                    m["mrr"]
                    for m in query_metrics
                ])),
                4
            ),
            "nDCG": round(
                float(np.mean([
                    m["ndcg"]
                    for m in query_metrics
                ])),
                4
            ),
        }

    print("\nRETRIEVAL METRICS")
    print("-" * 68)

    for k, metrics in metric_summary.items():

        print(
            f"{k:5} | "
            f"Recall: {metrics['Recall']:.4f} | "
            f"Precision: {metrics['Precision']:.4f} | "
            f"MRR: {metrics['MRR']:.4f} | "
            f"nDCG: {metrics['nDCG']:.4f}"
        )

    # --------------------------------------------------------
    # 7. Save evaluation outputs
    # --------------------------------------------------------

    print("\n[7/7] Saving evaluation outputs...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    evaluation_report = {
        "dataset": "GeneralQA Retrieval Evaluation",
        "version": "v3",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "embedding_model": MODEL_NAME,
        "corpus": {
            "generalqa_chunks": 56,
            "ecommerce_chunks": 2,
            "total_chunks": len(corpus),
        },
        "query_count": len(queries),
        "label_status": (
            "AI_PRELIMINARY_NOT_HUMAN_VERIFIED"
        ),
        "metrics": metric_summary,
    }

    save_json(
        OUTPUT_DIR / "retrieval_metrics_v3.json",
        evaluation_report
    )

    save_json(
        OUTPUT_DIR / "retrieval_rankings_v3.json",
        retrieval_results
    )

    with (
        OUTPUT_DIR / "per_query_metrics_v3.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fieldnames = [
            "query_id",
            "k",
            "recall",
            "precision",
            "mrr",
            "ndcg",
            "relevant_hits",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(per_query_results)

    print("\n" + "=" * 68)
    print("GENERALQA RETRIEVAL EVALUATION V3: PASS")
    print("=" * 68)

    print("\nSaved outputs:")

    print(
        OUTPUT_DIR
        / "retrieval_metrics_v3.json"
    )

    print(
        OUTPUT_DIR
        / "retrieval_rankings_v3.json"
    )

    print(
        OUTPUT_DIR
        / "per_query_metrics_v3.csv"
    )

    print("\nEmbedding files:")

    print(
        EMBEDDING_DIR
        / "document_embeddings.npy"
    )

    print(
        EMBEDDING_DIR
        / "query_embeddings.npy"
    )

    print(
        EMBEDDING_DIR
        / "corpus_metadata.json"
    )

    print("\nMaster KB unchanged.")
    print("Candidate v2 unchanged.")
    print("Retrieval testset v3 unchanged.")
    print("No vector database integration performed.")


if __name__ == "__main__":
    main()
