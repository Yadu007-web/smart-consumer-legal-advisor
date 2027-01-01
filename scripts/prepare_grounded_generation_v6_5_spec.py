import json
import csv
from pathlib import Path
from datetime import datetime


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULT_FILE = (
    ROOT
    / "data/knowledge_base/evaluation/"
    / "grounded_generation_v6_4_2/"
    / "grounded_generation_result_v6_4_2.json"
)

KB_FILE = (
    ROOT
    / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_DIR = (
    ROOT
    / "data/knowledge_base/evaluation/"
    / "grounded_generation_v6_5_spec"
)

OUTPUT_JSON = OUTPUT_DIR / "grounded_generation_v6_5_correction_spec.json"
OUTPUT_CSV = OUTPUT_DIR / "grounded_generation_v6_5_correction_spec.csv"


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_combined_answer(data):
    if isinstance(data, dict):
        if isinstance(data.get("combined_answer"), str):
            return data["combined_answer"]

        for value in data.values():
            result = find_combined_answer(value)
            if result:
                return result

    elif isinstance(data, list):
        for item in data:
            result = find_combined_answer(item)
            if result:
                return result

    return None


def walk_dicts(data):
    """Yield every dictionary contained in a nested JSON object."""
    if isinstance(data, dict):
        yield data

        for value in data.values():
            yield from walk_dicts(value)

    elif isinstance(data, list):
        for item in data:
            yield from walk_dicts(item)


def extract_chunk_id(record):
    for key in ("chunk_id", "id", "evidence_id"):
        value = record.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def extract_chunk_text(record):
    for key in (
        "text",
        "chunk_text",
        "content",
        "original_text",
        "source_text",
    ):
        value = record.get(key)

        if isinstance(value, str) and value.strip():
            return value

    return ""


def build_chunk_lookup(kb_data):
    lookup = {}

    for record in walk_dicts(kb_data):
        chunk_id = extract_chunk_id(record)

        if not chunk_id:
            continue

        text = extract_chunk_text(record)

        if text:
            lookup[chunk_id] = text

    return lookup


# ============================================================
# CORRECTION ISSUES
# ============================================================

ISSUES = [

    {
        "issue_id": "V65-001",
        "section": "Section 2(22)",
        "topic": "Definition of harm",
        "severity": "IMPORTANT",
        "problem": "The answer uses the expression 'pure economic loss'.",
        "required_correction": (
            "Remove the word 'pure'. Preserve the statutory exclusion "
            "of any commercial or economic loss, including direct, "
            "incidental or consequential loss."
        ),
        "recommended_wording": (
            "Section 2(22) excludes harm to the product itself and "
            "any commercial or economic loss, including direct, "
            "incidental or consequential loss."
        ),
        "evidence_ids": ["CPA_2019_S002_D022_C01"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-002",
        "section": "Section 2(34)",
        "topic": "Definition of product liability",
        "severity": "MODERATE",
        "problem": (
            "The explanation shortens the statutory definition "
            "and does not preserve its complete scope."
        ),
        "required_correction": (
            "Preserve the statutory relationship between a product "
            "manufacturer or product seller of any product or service, "
            "a defective product manufactured or sold, and deficiency "
            "in services relating to that product."
        ),
        "recommended_wording": (
            "Revise the explanation to closely follow the complete "
            "wording of Section 2(34), without narrowing the persons "
            "or services covered by the definition."
        ),
        "evidence_ids": ["CPA_2019_S002_D034_C01"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-003",
        "section": "Section 39(1)(d)",
        "topic": "Compensation",
        "severity": "MODERATE",
        "problem": (
            "The explanation does not fully preserve the connection "
            "between compensation and loss or injury suffered due to "
            "the negligence of the opposite party."
        ),
        "required_correction": (
            "Clarify that compensation under this clause concerns "
            "loss or injury suffered by the consumer due to negligence "
            "of the opposite party. Keep punitive damages separate."
        ),
        "recommended_wording": (
            "Preserve the statutory distinction between compensation "
            "for loss or injury caused by the opposite party's "
            "negligence and punitive damages where the Commission "
            "considers them appropriate."
        ),
        "evidence_ids": ["CPA_2019_S039_C02"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-004",
        "section": "Section 39(1)(k)",
        "topic": "Corrective advertisement",
        "severity": "IMPORTANT",
        "problem": (
            "The answer omits the qualification that the affected "
            "consumers are not conveniently identifiable."
        ),
        "required_correction": (
            "Restore the statutory qualification concerning a large "
            "number of consumers who are not conveniently identifiable."
        ),
        "recommended_wording": (
            "Where a large number of consumers are not conveniently "
            "identifiable, the Commission may direct the concerned "
            "party to issue an appropriate corrective advertisement "
            "to neutralise the effect of the misleading advertisement, "
            "at that party's cost."
        ),
        "evidence_ids": ["CPA_2019_S039_C04"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-005",
        "section": "Section 82",
        "topic": "Application of product liability chapter",
        "severity": "IMPORTANT",
        "problem": (
            "The generated answer adds a defect-origin requirement "
            "that is not expressly stated in the supplied Section 82 text."
        ),
        "required_correction": (
            "Remove the additional defect-origin condition. Use a "
            "close paraphrase of the statutory scope."
        ),
        "recommended_wording": (
            "This Chapter applies to every claim for compensation "
            "under a product liability action brought by a complainant "
            "for harm caused by a defective product manufactured by "
            "a product manufacturer, serviced by a product service "
            "provider, or sold by a product seller."
        ),
        "evidence_ids": ["CPA_2019_S082"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-006",
        "section": "Section 84(2)",
        "topic": "Heading and presentation",
        "severity": "LOW",
        "problem": (
            "The heading 'Strict Liability Regarding Warranties' "
            "may imply a broader legal conclusion than the provision."
        ),
        "required_correction": (
            "Use a neutral heading that does not introduce an "
            "additional legal characterization."
        ),
        "recommended_wording": (
            "Section 84(2): Express-warranty provision"
        ),
        "evidence_ids": ["CPA_2019_S084"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-007",
        "section": "Section 85(a)",
        "topic": "Product service provider liability",
        "severity": "MODERATE",
        "problem": (
            "The explanation does not fully preserve the statutory "
            "description of faulty, imperfect, deficient or inadequate "
            "service performance."
        ),
        "required_correction": (
            "Restore the qualification concerning quality, nature "
            "or manner of performance required by law, contract "
            "or otherwise."
        ),
        "recommended_wording": (
            "The explanation should retain the full statutory scope "
            "of faulty, imperfect, deficient or inadequate service "
            "performance in its quality, nature or manner, as required "
            "by law, contract or otherwise."
        ),
        "evidence_ids": ["CPA_2019_S085"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-008",
        "section": "Section 85(c)",
        "topic": "Instructions and warnings",
        "severity": "MODERATE",
        "problem": (
            "The explanation should more closely preserve the "
            "statutory purpose of preventing harm."
        ),
        "required_correction": (
            "Retain the requirement concerning adequate instructions "
            "or warnings necessary to prevent any harm."
        ),
        "recommended_wording": (
            "A product service provider may be liable where adequate "
            "instructions or warnings necessary to prevent any harm "
            "have not been issued."
        ),
        "evidence_ids": ["CPA_2019_S085"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-009",
        "section": "Section 86(d)",
        "topic": "Product seller liability",
        "severity": "MODERATE",
        "problem": (
            "The explanation omits the word 'warrant' from the "
            "statutory reference to service of notice or process."
        ),
        "required_correction": (
            "Restore the complete statutory phrase concerning "
            "service of notice, process or warrant."
        ),
        "recommended_wording": (
            "Preserve the complete statutory wording concerning "
            "service of notice, process or warrant."
        ),
        "evidence_ids": ["CPA_2019_S086__V2EMB01"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-010",
        "section": "Section 87(2)",
        "topic": "Exceptions concerning warnings or instructions",
        "severity": "IMPORTANT",
        "problem": (
            "The answer lists individual exceptions without clearly "
            "stating the common introductory limitation in subsection (2)."
        ),
        "required_correction": (
            "Before listing clauses (a) to (d), explain that subsection "
            "(2) concerns a product liability action based on failure "
            "to provide adequate warnings or instructions."
        ),
        "recommended_wording": (
            "Section 87(2) sets out circumstances relevant to a product "
            "liability action based on failure to provide adequate "
            "warnings or instructions. The following clauses should "
            "be read within that introductory scope."
        ),
        "evidence_ids": ["CPA_2019_S087__V2EMB01"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-011",
        "section": "Section 87(3)",
        "topic": "Obvious or commonly known danger",
        "severity": "MODERATE",
        "problem": (
            "The practical example risks relying too heavily on "
            "professional or industry knowledge."
        ),
        "required_correction": (
            "Ground the example in the characteristics of the product "
            "and the statutory wording about dangers that are obvious "
            "or commonly known, or ought to have been known."
        ),
        "recommended_wording": (
            "Avoid treating a user's professional expertise alone "
            "as sufficient. Explain the statutory test by reference "
            "to the characteristics of the product."
        ),
        "evidence_ids": ["CPA_2019_S087__V2EMB02"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-012",
        "section": "Section 86(b)",
        "topic": "Practical illustration",
        "severity": "MODERATE",
        "problem": (
            "The example must not present the seller's liability "
            "as an automatic result of altering a product."
        ),
        "required_correction": (
            "Keep the substantial-factor requirement and make clear "
            "that whether it is satisfied depends on the evidence."
        ),
        "recommended_wording": (
            "If a seller-made alteration is a substantial factor "
            "in causing harm, the facts may fall within Section 86(b). "
            "Whether the statutory condition is met depends on "
            "the evidence about the alteration and its causal role."
        ),
        "evidence_ids": ["CPA_2019_S086__V2EMB01"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-013",
        "section": "Section 87(1)",
        "topic": "Practical illustration",
        "severity": "MODERATE",
        "problem": (
            "The example must not add an unsupported statement that "
            "the exception applies regardless of warning adequacy."
        ),
        "required_correction": (
            "Remove any statement about warning status being irrelevant. "
            "Keep the explanation within the statutory conditions."
        ),
        "recommended_wording": (
            "Explain that Section 87(1) addresses a product seller "
            "where, at the time of harm, the product was misused, "
            "altered or modified. Do not add a separate conclusion "
            "about warning adequacy."
        ),
        "evidence_ids": ["CPA_2019_S087__V2EMB01"],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-014",
        "section": "Final answer structure",
        "topic": "Editorial consistency",
        "severity": "LOW",
        "problem": (
            "The combined answer contains a placeholder reserving "
            "Section 85 for Stage B, although Stage B already includes "
            "the Section 85 explanation. Numbering is also inconsistent."
        ),
        "required_correction": (
            "Remove the placeholder and renumber the final answer "
            "consistently. Avoid duplicate explanations."
        ),
        "recommended_wording": (
            "Produce one continuous, consistently numbered answer "
            "with each statutory section explained once."
        ),
        "evidence_ids": [],
        "regeneration_required": "YES",
    },

    {
        "issue_id": "V65-015",
        "section": "Citation presentation",
        "topic": "Citation placement",
        "severity": "MODERATE",
        "problem": (
            "Some citations appear in separate standalone paragraphs "
            "rather than directly beside the claims they support."
        ),
        "required_correction": (
            "Place each evidence ID directly after the sentence or "
            "paragraph supported by that evidence."
        ),
        "recommended_wording": (
            "Use the format: statutory explanation followed immediately "
            "by its supporting [CHUNK_ID] citation."
        ),
        "evidence_ids": [
            "CPA_2019_S082",
            "CPA_2019_S083",
            "CPA_2019_S086__V2EMB01",
            "CPA_2019_S087__V2EMB01",
            "CPA_2019_S087__V2EMB02",
        ],
        "regeneration_required": "YES",
    },
]


# ============================================================
# UNCITED CHUNKS — REVIEW, NOT AUTOMATICALLY ADD
# ============================================================

UNCITED_CHUNKS = [

    {
        "chunk_id": "CPA_2019_S002_D002_C01",
        "topic": "Appropriate laboratory",
        "recommendation": "OPTIONAL",
        "reason": (
            "Relevant if explaining laboratory recognition or "
            "testing of goods for defects. Not essential to the "
            "current general product-liability explanation."
        ),
    },

    {
        "chunk_id": "CPA_2019_S002_D005_C01",
        "topic": "Complainant",
        "recommendation": "CONSIDER_ADDING",
        "reason": (
            "Important when explaining who may file a consumer "
            "complaint, including consumer associations, governments, "
            "groups of consumers, legal representatives and guardians."
        ),
    },

    {
        "chunk_id": "CPA_2019_S002_D008_C01",
        "topic": "Consumer dispute",
        "recommendation": "OPTIONAL",
        "reason": (
            "Useful for explaining when a consumer complaint becomes "
            "a consumer dispute, but not essential to the current scope."
        ),
    },

    {
        "chunk_id": "CPA_2019_S002_D023_C01",
        "topic": "Injury",
        "recommendation": "CONSIDER_ADDING",
        "reason": (
            "Useful for distinguishing the statutory definition "
            "of injury from the separate definition of harm."
        ),
    },

    {
        "chunk_id": "CPA_2019_S002_D037_C02",
        "topic": "Exclusions from product seller definition",
        "recommendation": "CONSIDER_ADDING",
        "reason": (
            "Important qualifications when discussing who can be "
            "treated as a product seller and the scope of product "
            "seller liability."
        ),
    },

    {
        "chunk_id": "CPA_2019_S002_D047_C09",
        "topic": "Unfair trade practice examples",
        "recommendation": "CONSIDER_ADDING_IF_RELEVANT",
        "reason": (
            "Contains specific examples including refusal to take "
            "back defective goods and refund consideration, failure "
            "to issue bills, and disclosure of confidential information."
        ),
    },

    {
        "chunk_id": "CPA_2019_S039_C05",
        "topic": "Amounts credited to prescribed fund",
        "recommendation": "OPTIONAL",
        "reason": (
            "Procedural provision concerning amounts obtained "
            "under Section 39(1). Not necessary for a consumer-facing "
            "summary of available remedies."
        ),
    },

    {
        "chunk_id": "CPA_2019_S039_C06",
        "topic": "Difference of opinion",
        "recommendation": "OPTIONAL",
        "reason": (
            "Internal decision-making procedure of the District "
            "Commission. Not necessary for the current explanation "
            "of consumer remedies."
        ),
    },

    {
        "chunk_id": "CPA_2019_S039_C07",
        "topic": "Signing of orders",
        "recommendation": "OPTIONAL",
        "reason": (
            "Procedural provision concerning signatures on orders. "
            "Not necessary for the current consumer-facing explanation."
        ),
    },
]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("GROUNDED GENERATION V6.5 — CORRECTION SPECIFICATION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result_data = load_json(RESULT_FILE)
    kb_data = load_json(KB_FILE)

    answer = find_combined_answer(result_data)

    if not answer:
        raise ValueError(
            "Could not locate 'combined_answer' in V6.4.2 result JSON."
        )

    chunk_lookup = build_chunk_lookup(kb_data)

    # Collect evidence IDs used by the original V6.4.2 result.
    original_evidence_ids = result_data.get("evidence_ids", [])

    if not isinstance(original_evidence_ids, list):
        original_evidence_ids = []

    cited_ids = set()

    for issue in ISSUES:
        for chunk_id in issue["evidence_ids"]:
            cited_ids.add(chunk_id)

    # Add original evidence IDs to preserve the complete evidence record.
    cited_ids.update(original_evidence_ids)

    # Attach exact source text to every correction issue.
    enriched_issues = []

    for issue in ISSUES:
        item = dict(issue)

        source_texts = []

        for chunk_id in issue["evidence_ids"]:
            source_texts.append({
                "chunk_id": chunk_id,
                "source_text": chunk_lookup.get(chunk_id, ""),
                "source_found": chunk_id in chunk_lookup,
            })

        item["source_evidence"] = source_texts

        enriched_issues.append(item)

    # Attach source text to uncited chunks.
    enriched_uncited = []

    for item in UNCITED_CHUNKS:
        record = dict(item)
        chunk_id = item["chunk_id"]

        record["source_text"] = chunk_lookup.get(chunk_id, "")
        record["source_found"] = chunk_id in chunk_lookup

        enriched_uncited.append(record)

    # Evidence coverage checks.
    missing_issue_sources = sorted({
        chunk_id
        for issue in enriched_issues
        for chunk_id in issue["evidence_ids"]
        if chunk_id not in chunk_lookup
    })

    missing_uncited_sources = sorted({
        item["chunk_id"]
        for item in enriched_uncited
        if item["chunk_id"] not in chunk_lookup
    })

    # Final specification.
    specification = {
        "audit_name": "Grounded Generation V6.5 Correction Specification",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "base_version": "V6.4.2",
        "status": "PREPARATION_COMPLETE_PENDING_CORRECTION",
        "original_v6_4_2_preserved": True,
        "answer_length_characters": len(answer),
        "total_correction_issues": len(enriched_issues),
        "total_uncited_chunks_reviewed": len(enriched_uncited),
        "original_evidence_ids": sorted(original_evidence_ids),
        "correction_issues": enriched_issues,
        "uncited_chunk_review": enriched_uncited,
        "source_integrity": {
            "knowledge_base_file": str(KB_FILE),
            "chunks_found": len(chunk_lookup),
            "missing_correction_sources": missing_issue_sources,
            "missing_uncited_sources": missing_uncited_sources,
            "all_correction_sources_found": (
                len(missing_issue_sources) == 0
            ),
            "all_uncited_sources_found": (
                len(missing_uncited_sources) == 0
            ),
        },
        "next_step": (
            "Review the correction specification, then prepare "
            "Grounded Generation V6.5 using the approved corrections."
        ),
    }

    # Save JSON.
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(
            specification,
            f,
            indent=2,
            ensure_ascii=False
        )

    # Save CSV.
    csv_fields = [
        "issue_id",
        "section",
        "topic",
        "severity",
        "problem",
        "required_correction",
        "recommended_wording",
        "evidence_ids",
        "regeneration_required",
    ]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=csv_fields
        )

        writer.writeheader()

        for issue in enriched_issues:
            row = dict(issue)
            row["evidence_ids"] = "; ".join(
                row["evidence_ids"]
            )
            writer.writerow({
                field: row.get(field, "")
                for field in csv_fields
            })

    # ========================================================
    # REPORT
    # ========================================================

    print("\nCORRECTION SPECIFICATION")
    print("-" * 70)

    print(f"Correction issues: {len(enriched_issues)}")
    print(f"Uncited chunks reviewed: {len(enriched_uncited)}")
    print(f"Source chunks available: {len(chunk_lookup)}")

    severity_counts = {}

    for issue in enriched_issues:
        severity = issue["severity"]
        severity_counts[severity] = (
            severity_counts.get(severity, 0) + 1
        )

    print("\nISSUES BY SEVERITY")

    for severity, count in sorted(severity_counts.items()):
        print(f"{severity}: {count}")

    print("\nSOURCE INTEGRITY")
    print("-" * 70)

    print(
        "All correction sources found:",
        len(missing_issue_sources) == 0
    )

    print(
        "All uncited sources found:",
        len(missing_uncited_sources) == 0
    )

    if missing_issue_sources:
        print("\nMissing correction source IDs:")

        for chunk_id in missing_issue_sources:
            print(" -", chunk_id)

    if missing_uncited_sources:
        print("\nMissing uncited source IDs:")

        for chunk_id in missing_uncited_sources:
            print(" -", chunk_id)

    print("\nSAVED FILES")
    print("-" * 70)
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)

    print("\n" + "=" * 70)

    if missing_issue_sources or missing_uncited_sources:
        print("RESULT: REVIEW REQUIRED — SOME SOURCE CHUNKS ARE MISSING")
    else:
        print("RESULT: CORRECTION SPECIFICATION PREPARED")
        print("V6.4.2 remains unchanged.")
        print("No LLM generation was performed.")

    print("=" * 70)


if __name__ == "__main__":
    main()