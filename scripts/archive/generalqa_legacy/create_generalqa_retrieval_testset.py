import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNK_FILE = (
    PROJECT_ROOT
    / "data/knowledge_base/chunks/generalqa_candidate"
    / "generalqa_chunks_candidate_v1.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/knowledge_base/evaluation/generalqa"
)

JSON_OUTPUT = OUTPUT_DIR / "generalqa_retrieval_testset_v1.json"
CSV_OUTPUT = OUTPUT_DIR / "generalqa_retrieval_testset_v1.csv"


# expected_ids are the relevant GeneralQA records.
# master_kb_required indicates whether other legal chunks
# should also be retrieved to answer the query reliably.

TEST_CASES = [
    {
        "query_id": "GQ_TEST_001",
        "query": "I bought a mobile phone and it stopped working within two weeks. What can I do?",
        "expected_ids": ["GENERAL_046", "GENERAL_044"],
        "master_kb_required": True,
        "topic": "Defective product and remedies",
        "expected_provisions": "CPA Sections 39 and 69",
        "notes": "Remedies and limitation; facts and warranty terms matter."
    },
    {
        "query_id": "GQ_TEST_002",
        "query": "Can I get a refund if an online seller delivered a completely different product?",
        "expected_ids": ["GENERAL_009", "GENERAL_027", "GENERAL_046"],
        "master_kb_required": True,
        "topic": "E-commerce wrong product",
        "expected_provisions": "CPA Sections 2(47), 39, 86; E-Commerce Rules",
        "notes": "Marketplace role and seller obligations must be distinguished."
    },
    {
        "query_id": "GQ_TEST_003",
        "query": "The marketplace says it is only an intermediary and is not responsible. Is that always true?",
        "expected_ids": ["GENERAL_027"],
        "master_kb_required": True,
        "topic": "Marketplace liability",
        "expected_provisions": "CPA Sections 2(37), 83, 86 and E-Commerce Rules",
        "notes": "Avoid automatic liability conclusions."
    },
    {
        "query_id": "GQ_TEST_004",
        "query": "What are the six rights of consumers under Indian law?",
        "expected_ids": ["GENERAL_003"],
        "master_kb_required": True,
        "topic": "Consumer rights",
        "expected_provisions": "CPA Section 2(9)",
        "notes": "Check statutory wording."
    },
    {
        "query_id": "GQ_TEST_005",
        "query": "Does a person buying goods for business use qualify as a consumer?",
        "expected_ids": ["GENERAL_004", "GENERAL_005", "GENERAL_019"],
        "master_kb_required": True,
        "topic": "Consumer definition",
        "expected_provisions": "CPA Section 2(7)",
        "notes": "Self-employment livelihood exception is important."
    },
    {
        "query_id": "GQ_TEST_006",
        "query": "A pressure cooker exploded and injured me. Can I claim compensation from the manufacturer?",
        "expected_ids": ["GENERAL_013", "GENERAL_014", "GENERAL_015", "GENERAL_023"],
        "master_kb_required": True,
        "topic": "Product liability",
        "expected_provisions": "CPA Sections 2(22), 2(35), 83 and 84",
        "notes": "Do not assume liability without statutory grounds."
    },
    {
        "query_id": "GQ_TEST_007",
        "query": "Can a product seller be held responsible even if the manufacturer caused the defect?",
        "expected_ids": ["GENERAL_016", "GENERAL_025", "GENERAL_026"],
        "master_kb_required": True,
        "topic": "Product seller liability",
        "expected_provisions": "CPA Sections 2(37), 86 and 87",
        "notes": "Assess statutory grounds and exceptions."
    },
    {
        "query_id": "GQ_TEST_008",
        "query": "Where should I file a consumer complaint for a product worth Rs 30 lakh?",
        "expected_ids": ["GENERAL_036"],
        "master_kb_required": True,
        "topic": "Pecuniary jurisdiction",
        "expected_provisions": "Consumer Protection Jurisdiction Rules 2021",
        "notes": "Jurisdiction is based on consideration paid."
    },
    {
        "query_id": "GQ_TEST_009",
        "query": "Can I file a consumer complaint from the city where I currently live?",
        "expected_ids": ["GENERAL_037"],
        "master_kb_required": True,
        "topic": "Territorial jurisdiction",
        "expected_provisions": "CPA Section 34(2)",
        "notes": "Check statutory territorial grounds."
    },
    {
        "query_id": "GQ_TEST_010",
        "query": "How long do I have to file a consumer complaint after discovering a defect?",
        "expected_ids": ["GENERAL_044"],
        "master_kb_required": True,
        "topic": "Limitation",
        "expected_provisions": "CPA Section 69",
        "notes": "Two-year limitation and possible condonation."
    },
    {
        "query_id": "GQ_TEST_011",
        "query": "Do I need to send a legal notice before filing a consumer case?",
        "expected_ids": ["GENERAL_031", "GENERAL_042"],
        "master_kb_required": True,
        "topic": "Pre-litigation notice",
        "expected_provisions": "CPA complaint procedure",
        "notes": "Avoid saying notice is universally mandatory."
    },
    {
        "query_id": "GQ_TEST_012",
        "query": "Can I represent myself in a consumer commission without hiring a lawyer?",
        "expected_ids": ["GENERAL_043"],
        "master_kb_required": True,
        "topic": "Self-representation",
        "expected_provisions": "CPA complaint procedure",
        "notes": "Distinguish legal permission from practical assistance."
    },
    {
        "query_id": "GQ_TEST_013",
        "query": "How can I submit a consumer complaint online in India?",
        "expected_ids": ["GENERAL_035", "GENERAL_039", "GENERAL_040", "GENERAL_050"],
        "master_kb_required": True,
        "topic": "Online complaint filing",
        "expected_provisions": "CPA Sections 35 and 38",
        "notes": "Current e-Jagriti workflow; verify live portal instructions."
    },
    {
        "query_id": "GQ_TEST_014",
        "query": "How much court fee do I need to pay for a consumer complaint?",
        "expected_ids": ["GENERAL_045", "GENERAL_047"],
        "master_kb_required": True,
        "topic": "Consumer complaint fee",
        "expected_provisions": "CDRC Rules, Rule 7(2)",
        "notes": "Use the current fee schedule."
    },
    {
        "query_id": "GQ_TEST_015",
        "query": "Can I appeal if the District Consumer Commission rejects my complaint?",
        "expected_ids": ["GENERAL_048", "GENERAL_052"],
        "master_kb_required": True,
        "topic": "Consumer appeal",
        "expected_provisions": "CPA Section 41",
        "notes": "Check appealability, deadline and deposit conditions."
    },
    {
        "query_id": "GQ_TEST_016",
        "query": "Can my consumer dispute be resolved through mediation?",
        "expected_ids": ["GENERAL_041"],
        "master_kb_required": True,
        "topic": "Consumer mediation",
        "expected_provisions": "CPA Sections 37 and 74-81",
        "notes": "Check exclusions and procedural conditions."
    },
    {
        "query_id": "GQ_TEST_017",
        "query": "My bank rejected my complaint. Can I approach the RBI Ombudsman?",
        "expected_ids": ["GENERAL_034"],
        "master_kb_required": True,
        "topic": "Banking grievance",
        "expected_provisions": "RBI Integrated Ombudsman Scheme 2026",
        "notes": "Eligibility and prior bank complaint requirements apply."
    },
    {
        "query_id": "GQ_TEST_018",
        "query": "My insurance company has not resolved my claim complaint. What should I do?",
        "expected_ids": ["GENERAL_034"],
        "master_kb_required": True,
        "topic": "Insurance grievance",
        "expected_provisions": "IRDAI grievance mechanism and Insurance Ombudsman framework",
        "notes": "Insurer-first procedure and eligibility apply."
    },
    {
        "query_id": "GQ_TEST_019",
        "query": "My telecom operator is not resolving my network complaint. Can I complain directly to TRAI?",
        "expected_ids": ["GENERAL_034"],
        "master_kb_required": True,
        "topic": "Telecom grievance",
        "expected_provisions": "TRAI consumer grievance framework",
        "notes": "Provider Complaint Centre followed by Appellate Authority."
    },
    {
        "query_id": "GQ_TEST_020",
        "query": "Can I get compensation for mental agony caused by a defective product?",
        "expected_ids": ["GENERAL_046"],
        "master_kb_required": True,
        "topic": "Consumer compensation",
        "expected_provisions": "CPA Section 39",
        "notes": "Relief depends on facts and Commission findings."
    }
]


def main():

    print("=" * 65)
    print("GENERALQA RETRIEVAL TESTSET BUILDER")
    print("=" * 65)

    if not CHUNK_FILE.exists():
        raise FileNotFoundError(CHUNK_FILE)

    with CHUNK_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    available_ids = {
        chunk["metadata"]["source_entry_id"]
        for chunk in data["chunks"]
    }

    print("\n[1/5] Checking expected source IDs...")

    missing = []

    for case in TEST_CASES:
        for expected_id in case["expected_ids"]:
            if expected_id not in available_ids:
                missing.append(
                    (case["query_id"], expected_id)
                )

    if missing:
        for query_id, source_id in missing:
            print(f"MISSING: {query_id} -> {source_id}")

        raise ValueError(
            "Some expected IDs are not present in the candidate KB."
        )

    print("Expected source IDs: PASS")

    print("\n[2/5] Checking query uniqueness...")

    query_ids = [case["query_id"] for case in TEST_CASES]
    queries = [case["query"].strip().lower() for case in TEST_CASES]

    assert len(query_ids) == len(set(query_ids))
    assert len(queries) == len(set(queries))

    print("Unique query IDs:", len(query_ids))
    print("Unique queries:", len(queries))

    print("\n[3/5] Checking evaluation fields...")

    for case in TEST_CASES:
        required = [
            "query_id",
            "query",
            "expected_ids",
            "master_kb_required",
            "topic",
            "expected_provisions",
            "notes",
        ]

        for field in required:
            assert field in case and case[field] not in ("", None)

    print("Required fields: PASS")

    print("\n[4/5] Saving evaluation dataset...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "dataset": "GeneralQA Retrieval Evaluation",
        "version": "v1",
        "query_count": len(TEST_CASES),
        "candidate_chunk_count": len(available_ids),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "evaluation_status": "PRE_EMBEDDING_GOLD_SET",
        "queries": TEST_CASES,
    }

    with JSON_OUTPUT.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    with CSV_OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "query_id",
                "query",
                "expected_ids",
                "master_kb_required",
                "topic",
                "expected_provisions",
                "notes",
            ]
        )

        writer.writeheader()

        for case in TEST_CASES:
            row = case.copy()
            row["expected_ids"] = ";".join(case["expected_ids"])
            writer.writerow(row)

    print("\n[5/5] Final validation...")

    with JSON_OUTPUT.open("r", encoding="utf-8") as f:
        saved = json.load(f)

    assert len(saved["queries"]) == 20

    print("Evaluation queries:", len(saved["queries"]))
    print("Missing expected IDs:", 0)
    print("JSON validation: PASS")
    print("CSV generated: PASS")

    print("\n" + "=" * 65)
    print("RETRIEVAL TESTSET: CREATED")
    print("=" * 65)

    print("\nJSON:", JSON_OUTPUT)
    print("CSV :", CSV_OUTPUT)

    print("\nEmbeddings: NOT GENERATED")
    print("Retrieval testing: NOT STARTED")
    print("Master KB: UNCHANGED")


if __name__ == "__main__":
    main()