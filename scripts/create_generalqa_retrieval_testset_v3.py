
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone


# ============================================================
# GENERALQA RETRIEVAL TESTSET V3 BUILDER
#
# Purpose:
#   Update v2 preliminary relevance labels to v3.
#
# Important:
#   - Does not modify v1 or v2.
#   - Does not modify the master knowledge base.
#   - Does not generate embeddings.
#   - Labels remain AI preliminary, not human-verified.
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVALUATION_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "generalqa"
)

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

INPUT_JSON = (
    EVALUATION_DIR
    / "generalqa_retrieval_testset_v2.json"
)

INPUT_CSV = (
    EVALUATION_DIR
    / "generalqa_retrieval_relevance_labels_v2.csv"
)

OUTPUT_JSON = (
    EVALUATION_DIR
    / "generalqa_retrieval_testset_v3.json"
)

OUTPUT_CSV = (
    EVALUATION_DIR
    / "generalqa_retrieval_relevance_labels_v3.csv"
)


PROVENANCE = "AI_PRELIMINARY_NOT_HUMAN_VERIFIED"

REVIEW_STATUS = "AI_PRELIMINARY_REVIEW_REQUIRED"


# ============================================================
# NEW RELEVANCE ASSIGNMENTS
# ============================================================

NEW_ASSIGNMENTS = [
    {
        "query_id": "GQ_TEST_002",
        "source_id": "ECOM_2020_R06_C03",
        "judgment": "RELEVANT",
        "notes": (
            "E-Commerce Rules 2020 Rule 6(3): "
            "directly addresses marketplace seller obligations "
            "regarding take-back and refund for defective, "
            "deficient, spurious, incorrectly described or "
            "late-delivered goods, subject to the force majeure "
            "exception."
        ),
    },
    {
        "query_id": "GQ_TEST_002",
        "source_id": "ECOM_2020_R05_C02",
        "judgment": "PARTIALLY_RELEVANT",
        "notes": (
            "Rule 5(2): marketplace must require sellers to "
            "ensure that descriptions, images and other content "
            "accurately correspond to the goods. Useful "
            "supporting context for a wrong-product dispute."
        ),
    },
    {
        "query_id": "GQ_TEST_017",
        "source_id": "GENERAL_054",
        "judgment": "RELEVANT",
        "notes": (
            "Directly addresses banking grievance escalation "
            "and the RBI Ombudsman route."
        ),
    },
    {
        "query_id": "GQ_TEST_018",
        "source_id": "GENERAL_055",
        "judgment": "RELEVANT",
        "notes": (
            "Directly addresses insurance grievance escalation "
            "and the applicable IRDAI-related routes."
        ),
    },
    {
        "query_id": "GQ_TEST_019",
        "source_id": "GENERAL_056",
        "judgment": "RELEVANT",
        "notes": (
            "Directly addresses telecom grievance escalation "
            "through the provider's complaint and appellate "
            "mechanisms."
        ),
    },
]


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


def load_csv(path):

    if not path.exists():
        fail(f"File not found: {path}")

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:
            fail(f"CSV has no header: {path}")

        rows = list(reader)

        return reader.fieldnames, rows


def save_json(path, data):

    with path.open("w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )


def normalise_text(value):

    if value is None:
        return ""

    return str(value).strip()


# ============================================================
# BUILD SOURCE LOOKUP
# ============================================================

def build_source_map(candidate_data, master_data):

    source_map = {}

    # --------------------------------------------------------
    # Candidate GeneralQA chunks
    # --------------------------------------------------------

    if isinstance(candidate_data, list):

        candidate_chunks = candidate_data

    elif isinstance(candidate_data, dict):

        candidate_chunks = candidate_data.get(
            "chunks",
            []
        )

    else:

        fail("Unexpected candidate JSON structure.")

    for chunk in candidate_chunks:

        metadata = chunk.get("metadata", {})

        if not isinstance(metadata, dict):
            continue

        source_id = metadata.get("source_entry_id")

        if not source_id:
            continue

        source_map[source_id] = {
            "source_id": source_id,
            "source_question": (
                metadata.get("source_question")
                or metadata.get("question")
                or metadata.get("original_question")
                or ""
            ),
            "source_answer": (
                chunk.get("text")
                or metadata.get("proposed_corrected_answer")
                or metadata.get("answer")
                or ""
            ),
            "chunk_type": "generalqa",
            "metadata": metadata,
        }

    # --------------------------------------------------------
    # Integrated master legal knowledge base
    #
    # Actual schema:
    # Root is a list.
    # Identifier field is chunk_id.
    # --------------------------------------------------------

    if isinstance(master_data, list):

        master_chunks = master_data

    elif isinstance(master_data, dict):

        master_chunks = master_data.get(
            "chunks",
            []
        )

    else:

        fail("Unexpected master JSON structure.")

    for chunk in master_chunks:

        source_id = chunk.get("chunk_id")

        if not source_id:
            continue

        source_map[source_id] = {
            "source_id": source_id,
            "source_question": (
                chunk.get("section_title")
                or chunk.get("chunk_type")
                or source_id
            ),
            "source_answer": chunk.get("text", ""),
            "chunk_type": chunk.get("chunk_type", ""),
            "metadata": chunk,
        }

    return source_map


# ============================================================
# CREATE NEW CSV ASSIGNMENT ROW
# ============================================================

def create_assignment_row(
    query,
    source,
    judgment,
    notes,
    index,
    csv_columns
):

    row = {
        "index": str(index),
        "query_id": query["query_id"],
        "query": query["query"],
        "topic": query.get("topic", ""),
        "expected_provisions": query.get(
            "expected_provisions",
            ""
        ),
        "expected_source_id": source["source_id"],
        "source_question": source["source_question"],
        "source_answer": source["source_answer"],
        "review_status": REVIEW_STATUS,
        "relevance_judgment": judgment,
        "reviewer_notes": notes,
        "master_kb_required": "True",
        "missing_relevant_source_ids": "",
        "evaluation_notes": query.get(
            "evaluation_notes",
            ""
        ),
        "judgment_provenance": PROVENANCE,
        "dataset_version": "v3",
    }

    # Include only the intended CSV columns.
    return {
        column: row.get(column, "")
        for column in csv_columns
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 68)
    print("GENERALQA RETRIEVAL TESTSET V3 BUILDER")
    print("=" * 68)

    # --------------------------------------------------------
    # 1. Load inputs
    # --------------------------------------------------------

    print("\n[1/7] Loading v2 datasets...")

    v2_json = load_json(INPUT_JSON)

    csv_columns, v2_rows = load_csv(INPUT_CSV)

    candidate_data = load_json(CANDIDATE_FILE)

    master_data = load_json(MASTER_FILE)

    if v2_json.get("version") != "v2":
        fail("Input JSON is not version v2.")

    if len(v2_json.get("queries", [])) != 20:
        fail("Unexpected v2 query count.")

    if len(v2_rows) != 36:
        fail(
            f"Expected 36 v2 CSV assignments, "
            f"found {len(v2_rows)}."
        )

    print("V2 JSON: PASS")
    print("V2 CSV: PASS")
    print("Candidate v2: PASS")

    # --------------------------------------------------------
    # 2. Build source lookup
    # --------------------------------------------------------

    print("\n[2/7] Building source lookup...")

    source_map = build_source_map(
        candidate_data,
        master_data
    )

    required_source_ids = {
        assignment["source_id"]
        for assignment in NEW_ASSIGNMENTS
    }

    missing_sources = (
        required_source_ids - set(source_map.keys())
    )

    if missing_sources:

        fail(
            "New source chunks missing: "
            + ", ".join(sorted(missing_sources))
        )

    print("All five new source chunks found.")

    # --------------------------------------------------------
    # 3. Update relevance assignments
    # --------------------------------------------------------

    print("\n[3/7] Updating relevance assignments...")

    updated_testset = json.loads(
        json.dumps(v2_json)
    )

    query_lookup = {
        query["query_id"]: query
        for query in updated_testset["queries"]
    }

    if len(query_lookup) != 20:
        fail("Duplicate query IDs detected.")

    updated_rows = [
        dict(row)
        for row in v2_rows
    ]

    # Remove GENERAL_034 partial assignments
    # from GQ_TEST_017, GQ_TEST_018 and GQ_TEST_019.

    replacements = {
        "GQ_TEST_017",
        "GQ_TEST_018",
        "GQ_TEST_019",
    }

    updated_rows = [
        row
        for row in updated_rows
        if not (
            row["query_id"] in replacements
            and row["expected_source_id"] == "GENERAL_034"
        )
    ]

    # Remove the GENERAL_034 source from the
    # corresponding JSON partial-relevance lists.

    for query_id in replacements:

        query = query_lookup[query_id]

        query["partially_relevant_source_ids"] = [
            source_id
            for source_id in query.get(
                "partially_relevant_source_ids",
                []
            )
            if source_id != "GENERAL_034"
        ]

    # Add five new assignments.

    for assignment in NEW_ASSIGNMENTS:

        query_id = assignment["query_id"]
        source_id = assignment["source_id"]
        judgment = assignment["judgment"]

        if query_id not in query_lookup:
            fail(f"Unknown query ID: {query_id}")

        query = query_lookup[query_id]

        # Prevent duplicate assignment.
        existing = [
            row
            for row in updated_rows
            if (
                row["query_id"] == query_id
                and row["expected_source_id"] == source_id
            )
        ]

        if existing:
            fail(
                f"Assignment already exists: "
                f"{query_id} / {source_id}"
            )

        source = source_map[source_id]

        new_row = create_assignment_row(
            query=query,
            source=source,
            judgment=judgment,
            notes=assignment["notes"],
            index=len(updated_rows),
            csv_columns=csv_columns
        )

        updated_rows.append(new_row)

        if judgment == "RELEVANT":

            query["relevant_source_ids"].append(
                source_id
            )

        elif judgment == "PARTIALLY_RELEVANT":

            query["partially_relevant_source_ids"].append(
                source_id
            )

        elif judgment == "NOT_RELEVANT":

            query["not_relevant_source_ids"].append(
                source_id
            )

        else:

            fail(f"Unknown judgment: {judgment}")

    # Update JSON metadata.

    updated_testset["version"] = "v3"

    updated_testset["status"] = (
        "AI_PRELIMINARY_LABELS_NOT_HUMAN_VERIFIED"
    )

    updated_testset["label_provenance"] = PROVENANCE

    updated_testset["description"] = (
        "Version 3 updates the preliminary relevance "
        "assignments with E-Commerce Rules sources and "
        "specific banking, insurance and telecom grievance "
        "sources. Labels remain AI preliminary and have "
        "not been human verified."
    )

    updated_testset["query_count"] = len(
        updated_testset["queries"]
    )

    # --------------------------------------------------------
    # 4. Validate updated CSV
    # --------------------------------------------------------

    print("\n[4/7] Validating updated CSV...")

    seen_assignments = set()

    counts = Counter()

    for row in updated_rows:

        query_id = row["query_id"]

        source_id = row["expected_source_id"]

        judgment = row["relevance_judgment"]

        key = (query_id, source_id)

        if key in seen_assignments:
            fail(f"Duplicate assignment: {key}")

        seen_assignments.add(key)

        if judgment not in {
            "RELEVANT",
            "PARTIALLY_RELEVANT",
            "NOT_RELEVANT",
        }:

            fail(
                f"Invalid judgment for {key}: {judgment}"
            )

        counts[judgment] += 1

    if len(updated_rows) != 38:
        fail(
            f"Expected 38 assignments, "
            f"found {len(updated_rows)}."
        )

    expected_counts = {
        "RELEVANT": 30,
        "PARTIALLY_RELEVANT": 7,
        "NOT_RELEVANT": 1,
    }

    if dict(counts) != expected_counts:
        fail(
            f"Unexpected judgment distribution: "
            f"{dict(counts)}"
        )

    print("Unique assignments: PASS")
    print("Assignment count:", len(updated_rows))
    print("Judgment distribution:", dict(counts))

    # --------------------------------------------------------
    # 5. Update JSON testset
    # --------------------------------------------------------

    print("\n[5/7] Updating JSON testset...")

    for query in updated_testset["queries"]:

        for field in [
            "relevant_source_ids",
            "partially_relevant_source_ids",
            "not_relevant_source_ids",
            "missing_relevant_source_ids",
        ]:

            values = query.get(field, [])

            query[field] = sorted(set(values))

        query["label_provenance"] = PROVENANCE

    updated_testset["assignment_count"] = len(
        updated_rows
    )

    updated_testset["judgment_counts"] = dict(counts)

    # --------------------------------------------------------
    # 6. Cross-check JSON and CSV
    # --------------------------------------------------------

    print("\n[6/7] Cross-checking JSON and CSV...")

    rows_by_query = defaultdict(list)

    for row in updated_rows:

        rows_by_query[row["query_id"]].append(row)

    for query in updated_testset["queries"]:

        query_id = query["query_id"]

        query_rows = rows_by_query[query_id]

        csv_relevant = {
            row["expected_source_id"]
            for row in query_rows
            if row["relevance_judgment"] == "RELEVANT"
        }

        json_relevant = set(
            query["relevant_source_ids"]
        )

        if csv_relevant != json_relevant:
            fail(f"Relevant-source mismatch: {query_id}")

        csv_partial = {
            row["expected_source_id"]
            for row in query_rows
            if row["relevance_judgment"] == "PARTIALLY_RELEVANT"
        }

        json_partial = set(
            query["partially_relevant_source_ids"]
        )

        if csv_partial != json_partial:
            fail(f"Partial-source mismatch: {query_id}")

        csv_not_relevant = {
            row["expected_source_id"]
            for row in query_rows
            if row["relevance_judgment"] == "NOT_RELEVANT"
        }

        json_not_relevant = set(
            query["not_relevant_source_ids"]
        )

        if csv_not_relevant != json_not_relevant:
            fail(f"Not-relevant-source mismatch: {query_id}")

    missing_count = sum(
        len(query["missing_relevant_source_ids"])
        for query in updated_testset["queries"]
    )

    if missing_count != 0:
        fail("Unexpected missing relevant sources.")

    print("JSON/CSV relevance consistency: PASS")
    print("Missing relevant sources:", missing_count)

    # --------------------------------------------------------
    # 7. Save v3
    # --------------------------------------------------------

    print("\n[7/7] Saving v3 files...")

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Protect existing v3 files.

    if OUTPUT_JSON.exists():
        fail(
            f"Output already exists: {OUTPUT_JSON}. "
            "Inspect it before overwriting."
        )

    if OUTPUT_CSV.exists():
        fail(
            f"Output already exists: {OUTPUT_CSV}. "
            "Inspect it before overwriting."
        )

    # Remove unexpected bookkeeping index field
    # before CSV export, without dropping any
    # intended dataset columns.

    export_rows = []

    expected_columns = [
        column
        for column in csv_columns
        if column != "index"
    ]

    for row_number, row in enumerate(
        updated_rows,
        start=1
    ):

        cleaned_row = {
            key: value
            for key, value in row.items()
            if key != "index"
        }

        extra_fields = (
            set(cleaned_row.keys())
            - set(expected_columns)
        )

        if extra_fields:
            fail(
                f"Unexpected CSV fields in row "
                f"{row_number}: {extra_fields}"
            )

        missing_fields = (
            set(expected_columns)
            - set(cleaned_row.keys())
        )

        if missing_fields:
            fail(
                f"Missing CSV fields in row "
                f"{row_number}: {missing_fields}"
            )

        export_rows.append(cleaned_row)

    # Save JSON.

    save_json(
        OUTPUT_JSON,
        updated_testset
    )

    # Save CSV.

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=expected_columns
        )

        writer.writeheader()
        writer.writerows(export_rows)

    # --------------------------------------------------------
    # Final output verification
    # --------------------------------------------------------

    saved_json = load_json(OUTPUT_JSON)

    saved_columns, saved_rows = load_csv(
        OUTPUT_CSV
    )

    if len(saved_json["queries"]) != 20:
        fail("Saved JSON query count mismatch.")

    if len(saved_rows) != 38:
        fail("Saved CSV assignment count mismatch.")

    if saved_json["assignment_count"] != 38:
        fail("Saved JSON assignment count mismatch.")

    if set(saved_columns) != set(expected_columns):
        fail("Saved CSV column mismatch.")

    print("\n" + "=" * 68)
    print("GENERALQA RETRIEVAL TESTSET V3: PASS")
    print("=" * 68)

    print("Queries:", len(saved_json["queries"]))
    print("Assignments:", len(saved_rows))
    print("Judgments:", dict(counts))
    print("Missing relevant sources:", missing_count)

    print("\nFiles created:")

    print(OUTPUT_JSON)
    print(OUTPUT_CSV)

    print("\nV2 files were not modified.")
    print("Master knowledge base was not modified.")
    print("Candidate v2 was not modified.")
    print("Labels remain AI preliminary, not human verified.")


if __name__ == "__main__":
    main()
