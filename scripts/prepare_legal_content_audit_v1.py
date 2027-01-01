import json
import csv
import re
from pathlib import Path
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

KB_PATH = (
    ROOT / "data" / "knowledge_base" / "chunks" /
    "integrated" /
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

RESULT_PATH = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_4_2" /
    "grounded_generation_result_v6_4_2.json"
)

OUTPUT_DIR = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "legal_content_audit_v1"
)

CSV_PATH = OUTPUT_DIR / "legal_content_audit_v1.csv"
JSON_PATH = OUTPUT_DIR / "legal_content_audit_v1.json"


# ============================================================
# EXACT 28 EVIDENCE IDS
# ============================================================

EXPECTED_IDS = [

    # Section 2 definitions
    "CPA_2019_S002_D002_C01",
    "CPA_2019_S002_D005_C01",
    "CPA_2019_S002_D006_C01",
    "CPA_2019_S002_D006_C02",
    "CPA_2019_S002_D006_C03",
    "CPA_2019_S002_D008_C01",
    "CPA_2019_S002_D010_C01",
    "CPA_2019_S002_D022_C01",
    "CPA_2019_S002_D023_C01",
    "CPA_2019_S002_D034_C01",
    "CPA_2019_S002_D035_C01",
    "CPA_2019_S002_D037_C02",
    "CPA_2019_S002_D047_C09",

    # Section 39
    "CPA_2019_S039_C01",
    "CPA_2019_S039_C02",
    "CPA_2019_S039_C03",
    "CPA_2019_S039_C04",
    "CPA_2019_S039_C05",
    "CPA_2019_S039_C06",
    "CPA_2019_S039_C07",

    # Product liability
    "CPA_2019_S082",
    "CPA_2019_S083",
    "CPA_2019_S084",
    "CPA_2019_S085",

    # Section 86
    "CPA_2019_S086__V2EMB01",
    "CPA_2019_S086__V2EMB02",

    # Section 87
    "CPA_2019_S087__V2EMB01",
    "CPA_2019_S087__V2EMB02",
]


# ============================================================
# LOAD JSON
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"File not found:\n{path}"
        )

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# EXTRACT KNOWLEDGE BASE RECORDS
# ============================================================

ID_KEYS = [
    "chunk_id",
    "id",
    "record_id",
    "evidence_id",
]

TEXT_KEYS = [
    "text",
    "chunk_text",
    "content",
    "section_text",
]


def find_chunk_records(data):

    records = []

    def walk(obj):

        if isinstance(obj, dict):

            record_id = None
            record_text = None

            for key in ID_KEYS:

                if isinstance(obj.get(key), str):
                    record_id = obj[key]
                    break

            for key in TEXT_KEYS:

                if isinstance(obj.get(key), str):
                    record_text = obj[key]
                    break

            if record_id and record_text:
                records.append({
                    "id": record_id,
                    "text": record_text,
                    "original_record": obj,
                })

            for value in obj.values():

                if isinstance(value, (dict, list)):
                    walk(value)

        elif isinstance(obj, list):

            for item in obj:
                walk(item)

    walk(data)

    unique = {}

    for record in records:
        unique[record["id"]] = record

    return unique


# ============================================================
# EXTRACT GENERATED ANSWER
# ============================================================

def extract_answer(data):

    if not isinstance(data, dict):
        raise ValueError(
            "V6.4.2 result must be a JSON object."
        )

    answer = data.get("combined_answer")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(
            "combined_answer missing or empty."
        )

    return answer


# ============================================================
# EXTRACT CITED PASSAGES
# ============================================================

def extract_cited_passages(answer):

    paragraphs = re.split(
        r"\n\s*\n",
        answer
    )

    passages = defaultdict(list)

    for paragraph in paragraphs:

        citations = re.findall(
            r"\[([A-Z0-9_]+)\]",
            paragraph
        )

        for citation in set(citations):

            cleaned = paragraph.strip()

            if cleaned and cleaned not in passages[citation]:
                passages[citation].append(cleaned)

    return passages


# ============================================================
# PREPARE AUDIT RECORDS
# ============================================================

def prepare_audit_records(kb_records, answer):

    cited_passages = extract_cited_passages(answer)

    missing_ids = []
    records = []

    for evidence_id in EXPECTED_IDS:

        source = kb_records.get(evidence_id)

        if source is None:

            missing_ids.append(evidence_id)
            continue

        passages = cited_passages.get(
            evidence_id,
            []
        )

        records.append({

            "evidence_id": evidence_id,

            "source_text": source["text"],

            "generated_answer_passages": "\n\n".join(
                passages
            ),

            "citation_present": bool(passages),

            "legal_accuracy": "NOT_REVIEWED",

            "source_support": "NOT_REVIEWED",

            "omissions": "",

            "overstatements": "",

            "unsupported_claims": "",

            "review_notes": "",
        })

    return records, missing_ids


# ============================================================
# SAVE CSV
# ============================================================

def save_csv(records):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [

        "evidence_id",

        "source_text",

        "generated_answer_passages",

        "citation_present",

        "legal_accuracy",

        "source_support",

        "omissions",

        "overstatements",

        "unsupported_claims",

        "review_notes",
    ]

    with open(
        CSV_PATH,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(records)


# ============================================================
# SAVE JSON
# ============================================================

def save_json(records, missing_ids, answer):

    result = {

        "audit_version": "legal_content_audit_v1",

        "generation_version": "grounded_generation_v6_4_2",

        "audit_type": "source_to_answer_comparison",

        "llm_used_for_audit": False,

        "expected_evidence_count": len(EXPECTED_IDS),

        "retrieved_evidence_count": len(records),

        "missing_evidence_ids": missing_ids,

        "citation_present_count": sum(
            record["citation_present"]
            for record in records
        ),

        "citation_absent_count": sum(
            not record["citation_present"]
            for record in records
        ),

        "answer_length_characters": len(answer),

        "records": records,

        "review_status": "PENDING_MANUAL_LEGAL_REVIEW",

    }

    with open(
        JSON_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading V6.4.2 generated answer...")

    result = load_json(RESULT_PATH)

    answer = extract_answer(result)

    print("Loading original embedding-ready knowledge base...")

    kb_data = load_json(KB_PATH)

    kb_records = find_chunk_records(kb_data)

    print(
        "Knowledge base records discovered:",
        len(kb_records)
    )

    # --------------------------------------------------------
    # Validate expected evidence IDs
    # --------------------------------------------------------

    if len(EXPECTED_IDS) != 28:

        raise RuntimeError(
            f"Expected exactly 28 configured IDs, "
            f"found {len(EXPECTED_IDS)}."
        )

    if len(set(EXPECTED_IDS)) != 28:

        raise RuntimeError(
            "Duplicate IDs found in EXPECTED_IDS."
        )

    # --------------------------------------------------------
    # Prepare audit
    # --------------------------------------------------------

    print("\nPreparing source-to-answer comparisons...")

    records, missing_ids = prepare_audit_records(
        kb_records,
        answer
    )

    if len(records) != 28:

        raise RuntimeError(
            f"Expected exactly 28 audit records, "
            f"found {len(records)}."
        )

    if missing_ids:

        print("\nMissing evidence IDs:")

        for evidence_id in missing_ids:
            print(" -", evidence_id)

        raise RuntimeError(
            "Evidence preparation incomplete."
        )

    # --------------------------------------------------------
    # Verify source text and citation integrity
    # --------------------------------------------------------

    empty_sources = [
        record["evidence_id"]
        for record in records
        if not record["source_text"].strip()
    ]

    if empty_sources:

        raise RuntimeError(
            f"Empty source text found: {empty_sources}"
        )

    cited_count = sum(
        record["citation_present"]
        for record in records
    )

    uncited_count = len(records) - cited_count

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    save_csv(records)

    save_json(
        records,
        missing_ids,
        answer
    )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("LEGAL CONTENT AUDIT V1 — PREPARATION")
    print("=" * 70)

    print("Expected evidence chunks:", len(EXPECTED_IDS))
    print("Evidence chunks found:", len(records))
    print("Missing evidence chunks:", len(missing_ids))
    print("Evidence chunks cited:", cited_count)
    print("Evidence chunks not cited:", uncited_count)
    print("Empty source texts:", len(empty_sources))

    print("\nSaved audit worksheet:")
    print(CSV_PATH)

    print("\nSaved audit JSON:")
    print(JSON_PATH)

    print("\n" + "=" * 70)
    print("AUDIT PREPARATION COMPLETE")
    print("=" * 70)

    print("Legal review performed: NO")
    print("LLM used for audit: NO")
    print("Review status: PENDING_MANUAL_LEGAL_REVIEW")


if __name__ == "__main__":
    main()
