import json
import re
import time
from pathlib import Path

import requests


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

KB_PATH = (
    ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "integrated"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "grounded_generation_v5"
)

OUTPUT_PATH = OUTPUT_DIR / "grounded_generation_result_v5.json"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"

QUESTION = (
    "Explain the difference between an ordinary defective-goods "
    "complaint and a product liability action under the Consumer "
    "Protection Act, 2019. Explain the relevant definitions, "
    "manufacturer liability, service provider liability, seller "
    "liability, remedies, and exceptions."
)


# ============================================================
# EXACT EVIDENCE SELECTION
# ============================================================

SECTION_2_IDS = [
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
]

SECTION_39_IDS = [
    f"CPA_2019_S039_C{i:02d}"
    for i in range(1, 8)
]

OTHER_IDS = [
    "CPA_2019_S082",
    "CPA_2019_S083",
    "CPA_2019_S084",
    "CPA_2019_S085",
    "CPA_2019_S086__V2EMB01",
    "CPA_2019_S086__V2EMB02",
    "CPA_2019_S087__V2EMB01",
    "CPA_2019_S087__V2EMB02",
]

EXPECTED_IDS = SECTION_2_IDS + SECTION_39_IDS + OTHER_IDS


# ============================================================
# APPROVED CITATION MAP
# ============================================================

CITATION_MAP = {
    "Section 2 definitions": SECTION_2_IDS,

    "Section 39(1)(a)-(c)": [
        "CPA_2019_S039_C01"
    ],

    "Section 39(1)(d)-(f)": [
        "CPA_2019_S039_C02"
    ],

    "Section 39(1)(g)-(j)": [
        "CPA_2019_S039_C03"
    ],

    "Section 39(1)(k) onward": [
        "CPA_2019_S039_C04"
    ],

    "Section 82": [
        "CPA_2019_S082"
    ],

    "Section 83": [
        "CPA_2019_S083"
    ],

    "Section 84": [
        "CPA_2019_S084"
    ],

    "Section 85": [
        "CPA_2019_S085"
    ],

    "Section 86(a)-(d)": [
        "CPA_2019_S086__V2EMB01"
    ],

    "Section 86(e)": [
        "CPA_2019_S086__V2EMB02"
    ],

    "Section 87(1), 87(2)(a)-(b)": [
        "CPA_2019_S087__V2EMB01"
    ],

    "Section 87(2)(c)-(d), 87(3)": [
        "CPA_2019_S087__V2EMB02"
    ],
}


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

def get_chunk_id(record):
    metadata = record.get("metadata", {})

    return (
        record.get("chunk_id")
        or record.get("id")
        or metadata.get("chunk_id")
    )


def load_evidence():

    print("Loading knowledge base...")

    with open(KB_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    lookup = {}

    for record in records:

        chunk_id = get_chunk_id(record)

        if chunk_id:
            lookup[chunk_id] = record

    missing = [
        chunk_id
        for chunk_id in EXPECTED_IDS
        if chunk_id not in lookup
    ]

    if missing:
        raise ValueError(
            "Missing required evidence chunks:\n"
            + "\n".join(missing)
        )

    evidence = [
        lookup[chunk_id]
        for chunk_id in EXPECTED_IDS
    ]

    return evidence


# ============================================================
# EVIDENCE AUDIT
# ============================================================

def audit_evidence(evidence):

    print("\n" + "=" * 65)
    print("EVIDENCE SELECTION AUDIT")
    print("=" * 65)

    ids = [get_chunk_id(record) for record in evidence]

    checks = {
        "Exactly 28 evidence chunks": len(evidence) == 28,

        "Unique chunk IDs": len(ids) == len(set(ids)),

        "All Section 2 definitions included":
            all(x in ids for x in SECTION_2_IDS),

        "All 7 Section 39 chunks included":
            all(x in ids for x in SECTION_39_IDS),

        "Sections 82-85 included":
            all(x in ids for x in [
                "CPA_2019_S082",
                "CPA_2019_S083",
                "CPA_2019_S084",
                "CPA_2019_S085",
            ]),

        "Section 86 split children included":
            all(x in ids for x in [
                "CPA_2019_S086__V2EMB01",
                "CPA_2019_S086__V2EMB02",
            ]),

        "Section 87 split children included":
            all(x in ids for x in [
                "CPA_2019_S087__V2EMB01",
                "CPA_2019_S087__V2EMB02",
            ]),

        "No duplicate Section 86/87 parent records":
            "CPA_2019_S086" not in ids
            and "CPA_2019_S087" not in ids,

        "All evidence has nonempty text":
            all(
                isinstance(record.get("text"), str)
                and record["text"].strip()
                for record in evidence
            ),
    }

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    if not all(checks.values()):
        raise ValueError("Evidence audit failed.")

    print(f"\nTotal evidence chunks: {len(evidence)}")

    return checks


# ============================================================
# BUILD EVIDENCE CONTEXT
# ============================================================

def build_context(evidence):

    sections = []

    for record in evidence:

        chunk_id = get_chunk_id(record)
        text = record["text"]

        sections.append(
            f"""
[CHUNK_ID: {chunk_id}]
{text}
"""
        )

    return "\n".join(sections)


# ============================================================
# GENERATION PROMPT
# ============================================================

def build_prompt(context):

    return f"""
You are a careful Indian consumer-law information assistant.

Answer the user's question using ONLY the statutory evidence
provided below.

Do not use outside knowledge.
Do not invent statutory provisions.
Do not invent citation IDs.
Do not make assumptions about facts that were not supplied.

USER QUESTION:

{QUESTION}


============================================================
CRITICAL STATUTORY REFERENCE RULES
============================================================

1. The definition of "complaint" is in Section 2(6).

2. The definition of "defect" is in Section 2(10).

3. The definition of "harm" is in Section 2(22).

4. The definition of "product liability" is in Section 2(34).

5. The definition of "product liability action" is in
   Section 2(35).

6. Section 35 is NOT the definition of product liability action.
   Never describe Section 35 as that definition.

7. Product liability provisions are in Chapter VI,
   Sections 82 to 87.

8. Section 83 concerns the product liability action before
   the Consumer Commission.

9. Section 84 concerns product manufacturer liability.

10. Section 85 concerns product service provider liability.

11. Section 86 concerns product seller liability.

12. Section 87 concerns exceptions to product liability action.

Do not confuse Section 2 clause numbers with standalone
section numbers.


============================================================
STRICT CITATION RULES
============================================================

You MUST cite evidence using the exact CHUNK_ID shown
in the supplied evidence.

Never construct a citation ID yourself.

The following IDs are valid for Sections 84 and 85:

Section 84:
[CPA_2019_S084]

Section 85:
[CPA_2019_S085]

Do not write:
[CPA_2019_S084_C01]
[CPA_2019_S084_C02]
[CPA_2019_S085_C01]

For Section 86:

- Section 86(a)-(d):
  [CPA_2019_S086__V2EMB01]

- Section 86(e):
  [CPA_2019_S086__V2EMB02]

For Section 87:

- Section 87(1), 87(2)(a)-(b):
  [CPA_2019_S087__V2EMB01]

- Section 87(2)(c)-(d), 87(3):
  [CPA_2019_S087__V2EMB02]

For Section 39:

- Section 39(1)(a)-(c):
  [CPA_2019_S039_C01]

- Section 39(1)(d)-(f):
  [CPA_2019_S039_C02]

- Section 39(1)(g)-(j):
  [CPA_2019_S039_C03]

- Section 39(1)(k) onward:
  [CPA_2019_S039_C04]

For Section 2 definitions, use the exact supplied
Section 2 chunk IDs.

Every important legal statement must have a citation.

Do not cite a chunk unless its text supports the statement.


============================================================
LEGAL ACCURACY RULES
============================================================

A. ORDINARY DEFECTIVE-GOODS COMPLAINT

Explain that a complaint alleging defective goods can fall
within Section 2(6).

Explain the meaning of defect under Section 2(10).

Do not say that every defective-goods complaint requires
personal injury or property damage.

B. PRODUCT LIABILITY ACTION

Explain the definition in Section 2(35).

Explain that Chapter VI concerns compensation for harm
caused by a defective product.

Do not equate damage to the product itself with statutory
harm under Section 2(22).

Do not say that every defective product automatically
creates a product liability action.

C. MANUFACTURER LIABILITY

Explain the grounds under Section 84(1).

Explain Section 84(2) accurately.

Do not imply that the Section 84(2) rule removes the need
to establish the other applicable statutory requirements.

D. SERVICE PROVIDER LIABILITY

Explain the grounds under Section 85.

Do not invent additional grounds.

E. PRODUCT SELLER LIABILITY

Explain the specific grounds under Section 86.

Do not say that every retailer is automatically liable.

F. SECTION 39 REMEDIES

Map remedies to their correct subsections and evidence chunks.

Distinguish removal of defects, replacement, refund,
compensation, punitive damages, and product-liability
compensation.

Do not attribute a remedy to a subsection unless the
supplied text supports it.

G. SECTION 87 — COMPLETE EXPLANATION REQUIRED

Explain all three subsections.

Section 87(1):
Explain the specified misuse, alteration or modification
exception concerning a product seller.

Section 87(2):
Make clear that this subsection applies to product
liability actions based on failure to provide adequate
warnings or instructions.

Cover all four clauses:

(a) Workplace purchase by an employer and warnings or
instructions provided to that employer.

(b) Component or material used in another product, with
necessary warnings or instructions given to its purchaser,
where the harm was caused by use of the end product.

(c) Products legally meant to be used or dispensed only
by or under expert supervision, where reasonable means
were employed to give warnings or instructions to the
expert or class of experts.

(d) The complainant was under the influence of alcohol
or a prescription drug not prescribed by a medical
practitioner while using the product.

Section 87(3):
Explain the exception concerning dangers that are
obvious or commonly known, or ought to have been known
considering the product's characteristics.

Do not incorrectly present Section 87(1) as a blanket
exception against every product liability defendant.

Do not describe Section 87(2) as a general exception
for every product defect. It is limited to actions based
on failure to provide adequate warnings or instructions.


============================================================
RESPONSE STRUCTURE
============================================================

Use these headings:

1. Ordinary Defective-Goods Complaint
2. Product Liability Action
3. Meaning of Defect and Harm
4. Main Legal Differences
5. Manufacturer Liability
6. Product Service Provider Liability
7. Product Seller Liability
8. Remedies under Section 39
9. Exceptions under Section 87
10. Practical Examples

Use a concise comparison table.

Explain the Section 87 exceptions completely.

If the supplied evidence does not support a statement,
omit it rather than guessing.

Do not claim that a consumer will automatically win
a complaint or receive compensation.

Do not give a guaranteed legal outcome.

At the end, provide a short caution that the result
depends on the facts and evidence of the individual case.


============================================================
FINAL SELF-CHECK
============================================================

Before answering, check:

1. Did I cite product liability action as Section 2(35)?
2. Did I avoid citing standalone Section 35 for its definition?
3. Did I use only exact supplied chunk IDs?
4. Did I cite Sections 84 and 85 with their actual IDs?
5. Did I explain all of Section 87(1), (2)(a)-(d), and (3)?
6. Did I explain the limited scope of Section 87(2)?
7. Did I avoid treating ordinary product damage as statutory harm?
8. Did I distinguish ordinary defect remedies from product
   liability compensation?
9. Did I avoid unsupported legal statements?
10. Did I finish the complete answer?

If any check fails, correct the answer before returning it.


============================================================
SUPPLIED STATUTORY EVIDENCE
============================================================

{context}
"""


# ============================================================
# OLLAMA GENERATION
# ============================================================

def generate_answer(prompt):

    print("\nGenerating answer with Qwen 3.5 4B...")

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 8192,
            "num_predict": 4500,
        }
    }

    start = time.time()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=600
    )

    response.raise_for_status()

    result = response.json()

    elapsed = time.time() - start

    answer = result.get("message", {}).get("content", "")

    if not answer.strip():
        raise ValueError(
            "Ollama returned an empty answer. "
            "Check the model response."
        )

    eval_count = result.get("eval_count", 0)

    speed = (
        eval_count / elapsed
        if elapsed > 0 and eval_count
        else None
    )

    return answer, eval_count, elapsed, speed


# ============================================================
# CITATION AUDIT
# ============================================================

def audit_citations(answer, evidence):

    supplied_ids = {
        get_chunk_id(record)
        for record in evidence
    }

    approved_ids = {
        chunk_id
        for values in CITATION_MAP.values()
        for chunk_id in values
    }

    citations = re.findall(
        r"\[([A-Z0-9_]+)\]",
        answer
    )

    unique_citations = sorted(set(citations))

    valid_supplied = [
        x for x in unique_citations
        if x in supplied_ids
    ]

    valid_approved = [
        x for x in unique_citations
        if x in approved_ids
    ]

    invalid = [
        x for x in unique_citations
        if x not in supplied_ids
    ]

    not_approved = [
        x for x in unique_citations
        if x not in approved_ids
    ]

    checks = {
        "At least one evidence citation":
            len(unique_citations) > 0,

        "All cited IDs supplied":
            len(invalid) == 0,

        "All citations belong to approved map":
            len(not_approved) == 0,

        "Section 84 uses exact parent ID":
            (
                "CPA_2019_S084_C01" not in answer
                and "CPA_2019_S084_C02" not in answer
            ),

        "Section 85 uses exact parent ID":
            "CPA_2019_S085_C01" not in answer,

        "No incorrect Section 35 definition citation":
            "CPA_2019_S035_C01" not in answer,
    }

    print("\n" + "=" * 65)
    print("AUTOMATIC CITATION AUDIT")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print(f"\nUnique citations found: {len(unique_citations)}")
    print(f"Valid supplied citations: {len(valid_supplied)}")
    print(f"Valid approved citations: {len(valid_approved)}")

    if invalid:
        print("\nINVALID CITATIONS:")
        for item in invalid:
            print(item)

    if not_approved:
        print("\nCITATIONS OUTSIDE APPROVED MAP:")
        for item in not_approved:
            print(item)

    if not invalid and not not_approved:
        print("\nAll citation IDs are valid.")

    # Statutory reference checks
    statutory_checks = {
        "Section 2(35) mentioned":
            bool(re.search(r"Section\s+2\s*\(\s*35\s*\)", answer, re.I)),

        "Section 2(10) mentioned":
            bool(re.search(r"Section\s+2\s*\(\s*10\s*\)", answer, re.I)),

        "Section 2(22) mentioned":
            bool(re.search(r"Section\s+2\s*\(\s*22\s*\)", answer, re.I)),

        "Section 84 mentioned":
            bool(re.search(r"Section\s+84", answer, re.I)),

        "Section 85 mentioned":
            bool(re.search(r"Section\s+85", answer, re.I)),

        "Section 86 mentioned":
            bool(re.search(r"Section\s+86", answer, re.I)),

        "Section 87 mentioned":
            bool(re.search(r"Section\s+87", answer, re.I)),
    }

    print("\nSTATUTORY REFERENCE CHECKS:")

    for name, passed in statutory_checks.items():
        print(f"{name}: {'PASS' if passed else 'REVIEW'}")

    return {
        "checks": checks,
        "statutory_checks": statutory_checks,
        "unique_citations": unique_citations,
        "valid_supplied_citations": valid_supplied,
        "valid_approved_citations": valid_approved,
        "invalid_citations": invalid,
        "not_approved_citations": not_approved,
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    evidence,
    evidence_audit,
    answer,
    citation_audit,
    token_count,
    elapsed,
    speed
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {
        "version": "grounded_generation_v5",

        "model": MODEL,

        "question": QUESTION,

        "evidence_count": len(evidence),

        "evidence_ids": [
            get_chunk_id(record)
            for record in evidence
        ],

        "evidence_audit": evidence_audit,

        "answer": answer,

        "citation_audit": citation_audit,

        "generation": {
            "generated_tokens": token_count,
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_second": (
                round(speed, 2)
                if speed is not None
                else None
            ),
        },

        "limitations": [
            "Citation ID validation does not prove semantic support.",
            "Legal claims still require claim-to-source review.",
            "This is an experimental local LLM evaluation.",
            "Human legal review is required before production use."
        ]
    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\nOutput saved:")
    print(OUTPUT_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    evidence = load_evidence()

    evidence_audit = audit_evidence(evidence)

    print("\nSELECTED EVIDENCE")

    for record in evidence:
        print(
            f"{get_chunk_id(record)} | "
            f"{record.get('metadata', {}).get('chunk_type', 'unknown')}"
        )

    context = build_context(evidence)

    prompt = build_prompt(context)

    answer, token_count, elapsed, speed = generate_answer(prompt)

    print("\n" + "=" * 65)
    print("MODEL ANSWER")
    print("=" * 65)
    print(answer)

    citation_audit = audit_citations(
        answer,
        evidence
    )

    save_results(
        evidence,
        evidence_audit,
        answer,
        citation_audit,
        token_count,
        elapsed,
        speed
    )

    print("\n" + "=" * 65)
    print("GENERATION COMPLETE")
    print("=" * 65)

    print(f"Evidence chunks: {len(evidence)}")
    print(f"Generated tokens: {token_count}")

    if speed is not None:
        print(f"Generation speed: {speed:.2f} tokens/sec")

    if all(citation_audit["checks"].values()):
        print("Citation ID audit: PASS")
    else:
        print("Citation ID audit: REVIEW REQUIRED")


if __name__ == "__main__":
    main()