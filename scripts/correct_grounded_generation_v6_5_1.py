import json
import re
from pathlib import Path
from datetime import datetime


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/knowledge_base/evaluation/"
    "grounded_generation_v6_5/grounded_generation_result_v6_5.json"
)

KB_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_DIR = (
    ROOT / "data/knowledge_base/evaluation/"
    "grounded_generation_v6_5_1"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = OUTPUT_DIR / "grounded_generation_result_v6_5_1.json"
OUTPUT_TXT = OUTPUT_DIR / "grounded_generation_answer_v6_5_1.txt"
AUDIT_JSON = OUTPUT_DIR / "grounded_generation_v6_5_1_audit.json"


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def require_replacement(text, old, new, label):
    count = text.count(old)

    if count != 1:
        raise ValueError(
            f"{label}: expected exactly one occurrence, found {count}"
        )

    return text.replace(old, new, 1)


def get_chunk_text(records, chunk_id):
    for record in records:
        if record.get("chunk_id") == chunk_id:
            return record.get("text", "")

    return None


# ============================================================
# LOAD INPUTS
# ============================================================

print("=" * 70)
print("GROUNDED GENERATION V6.5.1 — TARGETED CORRECTION")
print("=" * 70)

print("\nLoading V6.5 baseline...")
baseline = load_json(INPUT_FILE)

answer = baseline.get("combined_answer")

if not isinstance(answer, str):
    raise TypeError(
        "combined_answer is not a string. "
        "Stopping to avoid modifying the wrong data."
    )

print("V6.5 answer loaded.")
print("Original characters:", len(answer))

print("\nLoading integrated knowledge base...")
kb = load_json(KB_FILE)

if isinstance(kb, dict):
    records = kb.get("chunks", [])
else:
    records = kb

if not isinstance(records, list):
    raise TypeError("Unexpected knowledge-base structure.")

print("Knowledge-base records:", len(records))


# ============================================================
# CORRECTION 1 — SECTION 2(37)
# ============================================================

print("\nApplying correction 1: Section 2(37)...")

answer = require_replacement(
    answer,
    "### G. Who is Excluded from Product Liability?",
    "### G. Who Is Excluded from the Definition of Product Seller?",
    "Section 2(37) heading"
)

answer = require_replacement(
    answer,
    'The definition of product liability **does not include**:',
    'The definition of **"product seller"** under Section 2(37) '
    'excludes the following persons:',
    "Section 2(37) introductory wording"
)


# ============================================================
# CORRECTION 2 — SECTION 84(2) HEADING
# ============================================================

print("Applying correction 2: Section 84(2)...")

answer = require_replacement(
    answer,
    "### B. Strict Liability Regarding Warranties",
    "### B. Express-Warranty Provision under Section 84(2)",
    "Section 84(2) heading"
)


# ============================================================
# CORRECTION 3 — SECTION 39 INTRODUCTION
# ============================================================

print("Applying correction 3: Section 39 introduction...")

old_section39 = (
    "Under Section 39, if the District Commission is satisfied "
    "that goods suffer from specified defects or that allegations "
    "regarding services, unfair trade practices, or product "
    "liability claims are proved, it may issue an order directing "
    "the opposite party to take one or more of the following actions:"
)

new_section39 = (
    "Under Section 39, where the District Commission is satisfied "
    "that the goods suffer from any of the defects specified in "
    "the Act, or that any of the allegations regarding services, "
    "unfair trade practices, restrictive trade practices, or "
    "product liability claims are proved, it may issue an order "
    "directing the opposite party to take one or more of the "
    "following actions:"
)

answer = require_replacement(
    answer,
    old_section39,
    new_section39,
    "Section 39 introductory paragraph"
)


# ============================================================
# CORRECTION 4 — ADD SECTION 87(1)
# ============================================================

print("Applying correction 4: Section 87(1)...")

section87_anchor = (
    "### Introductory Limitation\n"
)

section87_addition = (
    "### (1) Misuse, Alteration or Modification of the Product\n"
    "No product liability action shall lie against a product seller "
    "if, at the time of harm, the product was misused, altered or "
    "modified. The statutory condition concerns the state and use "
    "of the product at the time the harm occurred; whether it "
    "applies in a particular dispute depends on the evidence. "
    "[CPA_2019_S087__V2EMB01]\n\n"
)

answer = require_replacement(
    answer,
    section87_anchor,
    section87_addition + section87_anchor,
    "Section 87(1) insertion point"
)


# ============================================================
# SOURCE EVIDENCE VALIDATION
# ============================================================

print("\nValidating correction source chunks...")

required_sources = {
    "CPA_2019_S087__V2EMB01": [
        "misused",
        "altered",
        "modified"
    ],
    "CPA_2019_S037": []
}

source_checks = {}

for chunk_id, expected_terms in required_sources.items():

    source_text = get_chunk_text(records, chunk_id)

    if source_text is None:
        # Section 2(37) may be represented by a different chunk ID.
        if chunk_id == "CPA_2019_S037":
            matching = [
                r for r in records
                if "D037" in r.get("chunk_id", "")
            ]

            source_text = (
                matching[0].get("text", "")
                if matching else None
            )

    if source_text is None:
        source_checks[chunk_id] = {
            "found": False,
            "terms_found": []
        }
        continue

    lower_text = source_text.lower()

    source_checks[chunk_id] = {
        "found": True,
        "terms_found": [
            term for term in expected_terms
            if term.lower() in lower_text
        ]
    }


# Validate the Section 87(1) source specifically.
section87_source = get_chunk_text(
    records,
    "CPA_2019_S087__V2EMB01"
)

section87_source_valid = (
    section87_source is not None
    and all(
        term in section87_source.lower()
        for term in ["misused", "altered", "modified"]
    )
)

# Section 2(37) source may be stored in a D037 child chunk.
section237_sources = [
    r for r in records
    if "D037" in r.get("chunk_id", "")
]

section237_source_valid = (
    len(section237_sources) > 0
    and any(
        "product seller" in r.get("text", "").lower()
        for r in section237_sources
    )
)


# ============================================================
# STRUCTURAL AUDIT
# ============================================================

print("\nRunning structural audit...")

checks = {
    "Section 2(37) heading corrected":
        "Who Is Excluded from the Definition of Product Seller?"
        in answer,

    "Section 2(37) explanation corrected":
        'definition of **"product seller"** under Section 2(37)'
        in answer,

    "Section 84(2) heading corrected":
        "Express-Warranty Provision under Section 84(2)"
        in answer,

    "Section 39 includes restrictive trade practices":
        "unfair trade practices, restrictive trade practices,"
        in answer,

    "Section 87(1) heading included":
        "### (1) Misuse, Alteration or Modification of the Product"
        in answer,

    "Section 87(1) statutory condition included":
        "at the time of harm, the product was misused, altered or modified"
        in answer,

    "Section 87(1) citation included":
        "[CPA_2019_S087__V2EMB01]"
        in answer,

    "Section 87(2) introductory limitation retained":
        "Section 87(2) sets out circumstances relevant to a product "
        "liability action based on failure to provide adequate warnings "
        "or instructions."
        in answer,

    "Section 87(2)(a)-(d) retained":
        all(x in answer for x in [
            "### (a) Employer Purchase for Workplace Use",
            "### (b) Component or Material Used in End Product",
            "### (c) Use Under Expert Supervision",
            "### (d) Influence of Alcohol or Prescription Drugs"
        ]),

    "Section 87(3) retained":
        "### (3) Obvious or Commonly Known Dangers" in answer,

    "Original Section 39 remedies retained":
        all(f"### ({letter})" in answer
            for letter in "abcdefghijklmn"),

    "Original Section 86 grounds retained":
        all(term in answer for term in [
            "substantial control",
            "substantial factor",
            "express warranty",
            "service of notice or process or warrant",
            "reasonable care"
        ])
}


checks["Section 87(1) source exists"] = section87_source_valid
checks["Section 2(37) source exists"] = section237_source_valid


# ============================================================
# CITATION AUDIT
# ============================================================

citations = re.findall(r"\[([A-Z0-9_]+)\]", answer)

known_ids = {
    r.get("chunk_id")
    for r in records
    if r.get("chunk_id")
}

invalid_citations = sorted(set(citations) - known_ids)

citation_audit = {
    "total_citations": len(citations),
    "unique_citations": len(set(citations)),
    "invalid_citations": invalid_citations,
    "all_citations_exist_in_kb": len(invalid_citations) == 0
}


# ============================================================
# SAVE OUTPUTS
# ============================================================

print("\nSaving V6.5.1 outputs...")

result = {
    "version": "V6.5.1",
    "generation_method": "Deterministic targeted correction of V6.5",
    "generation_performed": False,
    "baseline_version": "V6.5",
    "corrections": [
        "Corrected Section 2(37) classification and heading.",
        "Added missing Section 87(1) explanation and citation.",
        "Renamed Section 84(2) heading.",
        "Clarified Section 39 introductory wording."
    ],
    "combined_answer": answer,
    "citation_audit": citation_audit,
    "structural_audit": checks,
    "source_checks": source_checks,
    "limitations": [
        "This is a deterministic textual correction, not new LLM generation.",
        "Structural checks do not establish complete legal accuracy.",
        "The corrected answer requires independent legal-content review."
    ]
}

save_json(OUTPUT_JSON, result)

with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
    f.write(answer)

audit = {
    "version": "V6.5.1",
    "timestamp": datetime.now().isoformat(),
    "checks": checks,
    "passed": sum(checks.values()),
    "failed": len(checks) - sum(checks.values()),
    "citation_audit": citation_audit,
    "source_checks": source_checks,
    "overall_structural_result": (
        "PASS" if all(checks.values())
        and citation_audit["all_citations_exist_in_kb"]
        else "REVIEW_REQUIRED"
    )
}

save_json(AUDIT_JSON, audit)


# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 70)
print("V6.5.1 CORRECTION REPORT")
print("=" * 70)

for label, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'} | {label}")

print("\nStructural checks:",
      f"{sum(checks.values())}/{len(checks)}")

print("Total citations:", citation_audit["total_citations"])
print("Unique citations:", citation_audit["unique_citations"])
print("Invalid citations:", len(invalid_citations))

print("\nSaved files:")
print(OUTPUT_JSON)
print(OUTPUT_TXT)
print(AUDIT_JSON)

print("\nRESULT:", audit["overall_structural_result"])