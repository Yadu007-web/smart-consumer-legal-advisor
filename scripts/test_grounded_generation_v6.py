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
    ROOT / "data" / "knowledge_base" / "chunks" /
    "integrated" /
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_DIR = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_2"
)

OUTPUT_PATH = OUTPUT_DIR / "grounded_generation_result_v6_2.json"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"

QUESTION = (
    "Explain the difference between an ordinary defective-goods "
    "complaint and a product liability action under the Consumer "
    "Protection Act, 2019. Explain the definitions, manufacturer "
    "liability, service provider liability, seller liability, "
    "remedies, exceptions, and practical examples."
)


# ============================================================
# EVIDENCE IDS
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

SUBSECTION_MAP = {

    "Section 39(1)(a)": "CPA_2019_S039_C01",
    "Section 39(1)(b)": "CPA_2019_S039_C01",
    "Section 39(1)(c)": "CPA_2019_S039_C01",

    "Section 39(1)(d)": "CPA_2019_S039_C02",
    "Section 39(1)(e)": "CPA_2019_S039_C02",
    "Section 39(1)(f)": "CPA_2019_S039_C02",

    "Section 39(1)(g)": "CPA_2019_S039_C03",
    "Section 39(1)(h)": "CPA_2019_S039_C03",
    "Section 39(1)(i)": "CPA_2019_S039_C03",
    "Section 39(1)(j)": "CPA_2019_S039_C03",

    "Section 39(1)(k)": "CPA_2019_S039_C04",
    "Section 39(1)(l)": "CPA_2019_S039_C04",
    "Section 39(1)(m)": "CPA_2019_S039_C04",
    "Section 39(1)(n)": "CPA_2019_S039_C04",

    "Section 86(a)": "CPA_2019_S086__V2EMB01",
    "Section 86(b)": "CPA_2019_S086__V2EMB01",
    "Section 86(c)": "CPA_2019_S086__V2EMB01",
    "Section 86(d)": "CPA_2019_S086__V2EMB01",
    "Section 86(e)": "CPA_2019_S086__V2EMB02",

    "Section 87(1)": "CPA_2019_S087__V2EMB01",
    "Section 87(2)(a)": "CPA_2019_S087__V2EMB01",
    "Section 87(2)(b)": "CPA_2019_S087__V2EMB01",
    "Section 87(2)(c)": "CPA_2019_S087__V2EMB02",
    "Section 87(2)(d)": "CPA_2019_S087__V2EMB02",
    "Section 87(3)": "CPA_2019_S087__V2EMB02",
}


# ============================================================
# LOAD EVIDENCE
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
            "Missing evidence:\n" + "\n".join(missing)
        )

    return [
        lookup[chunk_id]
        for chunk_id in EXPECTED_IDS
    ]


# ============================================================
# EVIDENCE AUDIT
# ============================================================

def audit_evidence(evidence):

    ids = [
        get_chunk_id(record)
        for record in evidence
    ]

    checks = {

        "Exactly 28 evidence chunks":
            len(evidence) == 28,

        "Unique evidence IDs":
            len(ids) == len(set(ids)),

        "All Section 2 chunks included":
            all(x in ids for x in SECTION_2_IDS),

        "All Section 39 chunks included":
            all(x in ids for x in SECTION_39_IDS),

        "Sections 82-85 included":
            all(x in ids for x in [
                "CPA_2019_S082",
                "CPA_2019_S083",
                "CPA_2019_S084",
                "CPA_2019_S085",
            ]),

        "Section 86 children included":
            all(x in ids for x in [
                "CPA_2019_S086__V2EMB01",
                "CPA_2019_S086__V2EMB02",
            ]),

        "Section 87 children included":
            all(x in ids for x in [
                "CPA_2019_S087__V2EMB01",
                "CPA_2019_S087__V2EMB02",
            ]),

        "No Section 86/87 parent records":
            "CPA_2019_S086" not in ids
            and "CPA_2019_S087" not in ids,

        "All evidence text is nonempty":
            all(
                isinstance(x.get("text"), str)
                and x["text"].strip()
                for x in evidence
            ),
    }

    print("\n" + "=" * 65)
    print("EVIDENCE AUDIT")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    if not all(checks.values()):
        raise ValueError("Evidence audit failed.")

    print(f"\nEvidence chunks: {len(evidence)}")

    return checks


# ============================================================
# BUILD CONTEXT
# ============================================================

def build_context(evidence):

    parts = []

    for record in evidence:

        chunk_id = get_chunk_id(record)

        parts.append(
            f"\n[CHUNK_ID: {chunk_id}]\n"
            f"{record['text']}\n"
        )

    return "\n".join(parts)


# ============================================================
# GENERATION PROMPT
# ============================================================

def build_prompt(context):

    return f"""
You are an Indian consumer-law information assistant.

Answer only from the statutory evidence supplied below.

Do not use outside legal knowledge.
Do not invent legal provisions.
Do not invent citation IDs.
Do not make unsupported legal conclusions.

QUESTION:

{QUESTION}


============================================================
MANDATORY STATUTORY REFERENCES
============================================================

Use these exact references:

- Complaint: Section 2(6)
- Defect: Section 2(10)
- Harm: Section 2(22)
- Product liability: Section 2(34)
- Product liability action: Section 2(35)
- Product liability chapter: Chapter VI, Sections 82-87
- Manufacturer: Section 84
- Product service provider: Section 85
- Product seller: Section 86
- Exceptions: Section 87
- Remedies: Section 39

The definition of product liability action is Section 2(35).

Do not confuse it with standalone Section 35.


============================================================
STRICT CITATION RULES
============================================================

Use only exact chunk IDs supplied in the evidence.

Section 84:
[CPA_2019_S084]

Section 85:
[CPA_2019_S085]

Section 86(a)-(d):
[CPA_2019_S086__V2EMB01]

Section 86(e):
[CPA_2019_S086__V2EMB02]

Section 87(1):
[CPA_2019_S087__V2EMB01]

Section 87(2)(a)-(b):
[CPA_2019_S087__V2EMB01]

Section 87(2)(c)-(d):
[CPA_2019_S087__V2EMB02]

Section 87(3):
[CPA_2019_S087__V2EMB02]

Section 39(1)(a)-(c):
[CPA_2019_S039_C01]

Section 39(1)(d)-(f):
[CPA_2019_S039_C02]

Section 39(1)(g)-(j):
[CPA_2019_S039_C03]

Section 39(1)(k) onward:
[CPA_2019_S039_C04]

For Section 2 definitions, use the matching supplied Section 2 ID.

Never write a citation for an unsupplied parent record.

Each citation must be a separate bracket.

Do not combine IDs inside one bracket.

Every important legal statement needs a supporting citation.


============================================================
SECTION 39 — REMEDIES
============================================================

Write 14 separate bullets.

Every bullet MUST begin with the exact subsection label.

Example:

- Section 39(1)(a): Explanation of remedy. [CPA_2019_S039_C01]

Required labels:

- Section 39(1)(a)
- Section 39(1)(b)
- Section 39(1)(c)
- Section 39(1)(d)
- Section 39(1)(e)
- Section 39(1)(f)
- Section 39(1)(g)
- Section 39(1)(h)
- Section 39(1)(i)
- Section 39(1)(j)
- Section 39(1)(k)
- Section 39(1)(l)
- Section 39(1)(m)
- Section 39(1)(n)

Citation mapping:

(a), (b), (c) -> C01
(d), (e), (f) -> C02
(g), (h), (i), (j) -> C03
(k) onward -> C04

Do not use C01 as a general citation for every remedy.

Only explain a remedy if supported by its statutory text.


============================================================
SECTION 86 — PRODUCT SELLER LIABILITY
============================================================

Write exactly five separate bullets.

Every bullet MUST begin with its exact subsection label.

Required labels:

- Section 86(a)
- Section 86(b)
- Section 86(c)
- Section 86(d)
- Section 86(e)

Citation mapping:

(a)-(d) -> CPA_2019_S086__V2EMB01
(e) -> CPA_2019_S086__V2EMB02

Do not combine multiple grounds into one bullet.

Do not use the parent ID CPA_2019_S086.

Explain the actual statutory conditions carefully.

Do not imply every retailer is automatically liable.


============================================================
SECTION 87 — EXCEPTIONS
============================================================

Write exactly six separate bullets.

Every bullet MUST begin with its exact subsection label.

Required labels:

- Section 87(1)
- Section 87(2)(a)
- Section 87(2)(b)
- Section 87(2)(c)
- Section 87(2)(d)
- Section 87(3)

Citation mapping:

87(1) -> V2EMB01
87(2)(a) -> V2EMB01
87(2)(b) -> V2EMB01
87(2)(c) -> V2EMB02
87(2)(d) -> V2EMB02
87(3) -> V2EMB02

IMPORTANT LEGAL QUALIFICATIONS:

1. Section 87(1) concerns a product liability action against
   a product seller in the specified circumstances of misuse,
   alteration or modification.

2. Section 87(2) concerns specified failure-to-warn or
   instruction situations involving manufacturers.

3. Section 87(2)(d) includes the qualification that the
   prescription drug was NOT prescribed by a medical practitioner.

4. Do not omit this qualification.

5. Do not claim that merely failing to read a product label
   automatically establishes statutory misuse.

6. Do not describe these exceptions as automatically applying
   to every defendant or every product liability claim.

7. Explain the statutory conditions, not broad assumptions.


============================================================
LEGAL ACCURACY REQUIREMENTS
============================================================

1. An ordinary defective-goods complaint does not require
   personal injury or damage to other property.

2. A product liability action requires statutory harm.

3. Harm to the product itself and commercial/economic loss
   are excluded from Section 2(22).

4. Do not imply every defective product automatically gives
   rise to product liability.

5. Explain manufacturer liability under Section 84 accurately.

6. Do not overgeneralise Section 84(2).

7. Explain service provider liability under Section 85.

8. Explain the specific grounds for seller liability under
   Section 86.

9. Distinguish ordinary consumer remedies from compensation
   in a product liability action.

10. Do not guarantee any legal outcome.

11. If the supplied text does not support a claim, omit it.


============================================================
RESPONSE FORMAT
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

Section 86 must contain five separately labelled bullets.

Section 87 must contain six separately labelled bullets.

Section 39 must contain fourteen separately labelled bullets.

Every subsection bullet must contain:
- Exact subsection reference
- Explanation
- Correct citation

Place the citation on the same line as the subsection reference.

For example:

- Section 86(a): Explanation. [CPA_2019_S086__V2EMB01]

Do not combine several subsections into one bullet.

Do not invent subsection references or citation IDs.

Finish with a short caution that outcomes depend on
the facts and evidence of each case.


============================================================
FINAL SELF-CHECK
============================================================

Before returning the answer:

- Explicitly identify Section 2(35).
- Use exact Section 84 and Section 85 parent IDs.
- Write all five Section 86 bullets separately.
- Write all six Section 87 bullets separately.
- Write all fourteen Section 39 bullets separately.
- Use the correct citation for each subsection.
- Preserve the prescription-drug qualification in Section 87(2)(d).
- Do not treat failure to read a label as automatic misuse.
- Do not include unsupported claims.

If a citation cannot be verified against the supplied evidence,
omit the claim rather than inventing a citation.


============================================================
SUPPLIED EVIDENCE
============================================================

{context}
"""


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(prompt):

    payload = {
        "model": MODEL,

        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],

        "stream": False,
        "think": False,

        "options": {
            "temperature": 0.0,
            "num_ctx": 8192,
            "num_predict": 4500,
        },
    }

    print("\nGenerating answer with Qwen 3.5 4B...")

    start = time.time()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=600,
    )

    response.raise_for_status()

    result = response.json()

    elapsed = time.time() - start

    answer = result.get(
        "message", {}
    ).get("content", "")

    if not answer.strip():
        raise ValueError("Ollama returned an empty answer.")

    token_count = result.get("eval_count", 0)

    speed = (
        token_count / elapsed
        if elapsed > 0 and token_count
        else None
    )

    return answer, token_count, elapsed, speed


# ============================================================
# CITATION EXTRACTION
# ============================================================

def extract_citations(text):

    return re.findall(
        r"\[([A-Z0-9_]+)\]",
        text
    )


# ============================================================
# GENERAL CITATION AUDIT
# ============================================================

def general_citation_audit(answer, evidence):

    supplied = {
        get_chunk_id(record)
        for record in evidence
    }

    citations = extract_citations(answer)

    unique = sorted(set(citations))

    invalid = [
        citation
        for citation in unique
        if citation not in supplied
    ]

    checks = {

        "At least one citation":
            len(citations) > 0,

        "All citation IDs supplied":
            len(invalid) == 0,

        "No Section 86 parent citation":
            "CPA_2019_S086" not in unique,

        "No Section 87 parent citation":
            "CPA_2019_S087" not in unique,

        "No invented Section 84 child IDs":
            not any(
                x.startswith("CPA_2019_S084_")
                for x in unique
            ),

        "No invented Section 85 child IDs":
            not any(
                x.startswith("CPA_2019_S085_")
                for x in unique
            ),

        "Section 2(35) explicitly referenced":
            bool(re.search(
                r"Section\s+2\s*\(\s*35\s*\)",
                answer,
                re.I
            )),

        "Section 87(2)(d) qualification included":
            bool(re.search(
                r"not prescribed by a medical practitioner",
                answer,
                re.I
            )),
    }

    return {
        "checks": checks,
        "citations": unique,
        "invalid_citations": invalid,
    }


# ============================================================
# STRICT SUBSECTION BULLET AUDIT V6.2
# ============================================================

def audit_subsection_citations(answer):

    print("\n" + "=" * 65)
    print("STRICT SUBSECTION BULLET AUDIT V6.2")
    print("=" * 65)

    lines = answer.splitlines()

    results = []

    for subsection, expected_id in SUBSECTION_MAP.items():

        matching_lines = []

        # Only recognize actual bullet lines.
        # The statutory label must appear at the beginning
        # of the bullet, not merely somewhere in its explanation.

        for line in lines:

            normalized = line.strip()

            pattern = (
                r"^[-*]\s+"
                r"\**"
                + re.escape(subsection)
                + r"\b"
            )

            if re.search(
                pattern,
                normalized,
                re.I
            ):
                matching_lines.append(normalized)

        if not matching_lines:

            results.append({
                "subsection": subsection,
                "expected_id": expected_id,
                "status": "MISSING_SUBSECTION_BULLET",
                "found_ids": [],
                "matching_lines": [],
            })

            continue

        found_ids = []

        for line in matching_lines:

            found_ids.extend(
                extract_citations(line)
            )

        found_ids = sorted(set(found_ids))

        if expected_id in found_ids:

            status = "PASS"

        elif found_ids:

            status = "WRONG_CITATION"

        else:

            status = "MISSING_CITATION"

        results.append({

            "subsection": subsection,
            "expected_id": expected_id,
            "found_ids": found_ids,
            "status": status,
            "matching_lines": matching_lines,
        })

    for item in results:

        print(
            f"{item['subsection']}: "
            f"{item['status']} | "
            f"Expected: {item['expected_id']} | "
            f"Found: {item['found_ids']}"
        )

    pass_count = sum(
        x["status"] == "PASS"
        for x in results
    )

    wrong_count = sum(
        x["status"] == "WRONG_CITATION"
        for x in results
    )

    missing_bullet = sum(
        x["status"] == "MISSING_SUBSECTION_BULLET"
        for x in results
    )

    missing_citation = sum(
        x["status"] == "MISSING_CITATION"
        for x in results
    )

    print("\nTotal subsection checks:", len(results))
    print("Passed:", pass_count)
    print("Wrong citations:", wrong_count)
    print("Missing subsection bullets:", missing_bullet)
    print("Missing citations:", missing_citation)

    return {

        "results": results,
        "total": len(results),
        "passed": pass_count,
        "wrong_citations": wrong_count,
        "missing_subsection_bullets": missing_bullet,
        "missing_citations": missing_citation,
    }


# ============================================================
# SECTION 87 CONTENT CHECK
# ============================================================

def section_87_content_audit(answer):

    print("\n" + "=" * 65)
    print("SECTION 87 CONTENT AUDIT")
    print("=" * 65)

    checks = {

        "Section 87(2)(d) prescription qualification":
            bool(re.search(
                r"not prescribed by a medical practitioner",
                answer,
                re.I
            )),

        "No automatic label-reading misuse claim":
            not bool(re.search(
                r"not reading (?:the )?(?:product )?label "
                r"(?:automatically|itself) "
                r"(?:establishes|constitutes) misuse",
                answer,
                re.I
            )),

        "Section 87(1) identified":
            bool(re.search(
                r"Section\s+87\s*\(\s*1\s*\)",
                answer,
                re.I
            )),

        "Section 87(2) identified":
            bool(re.search(
                r"Section\s+87\s*\(\s*2\s*\)",
                answer,
                re.I
            )),
    }

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return checks


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    evidence,
    evidence_audit,
    answer,
    general_audit,
    subsection_audit,
    section_87_audit,
    token_count,
    elapsed,
    speed,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {

        "version": "grounded_generation_v6_2",

        "model": MODEL,

        "question": QUESTION,

        "evidence_count": len(evidence),

        "evidence_ids": [
            get_chunk_id(record)
            for record in evidence
        ],

        "evidence_audit": evidence_audit,

        "answer": answer,

        "general_citation_audit": general_audit,

        "subsection_citation_audit": subsection_audit,

        "section_87_content_audit": section_87_audit,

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

            "Subsection audit checks bullet formatting and citation placement.",

            "It does not prove semantic support for a legal claim.",

            "The Section 87 content audit checks selected wording only.",

            "Human legal review remains necessary.",

            "This is an experimental local LLM evaluation.",
        ],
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
        print(get_chunk_id(record))

    context = build_context(evidence)

    prompt = build_prompt(context)

    answer, token_count, elapsed, speed = generate_answer(prompt)

    print("\n" + "=" * 65)
    print("MODEL ANSWER")
    print("=" * 65)

    print(answer)

    general_audit = general_citation_audit(
        answer,
        evidence
    )

    subsection_audit = audit_subsection_citations(
        answer
    )

    section_87_audit = section_87_content_audit(
        answer
    )

    print("\n" + "=" * 65)
    print("GENERAL CITATION AUDIT")
    print("=" * 65)

    for name, passed in general_audit["checks"].items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if general_audit["invalid_citations"]:

        print("\nInvalid citation IDs:")

        for citation in general_audit["invalid_citations"]:
            print(citation)

    save_results(
        evidence,
        evidence_audit,
        answer,
        general_audit,
        subsection_audit,
        section_87_audit,
        token_count,
        elapsed,
        speed,
    )

    print("\n" + "=" * 65)
    print("GENERATION COMPLETE")
    print("=" * 65)

    print("Evidence chunks:", len(evidence))
    print("Generated tokens:", token_count)

    if speed is not None:
        print(f"Generation speed: {speed:.2f} tokens/sec")

    all_general_pass = all(
        general_audit["checks"].values()
    )

    all_subsection_pass = (
        subsection_audit["wrong_citations"] == 0
        and subsection_audit["missing_subsection_bullets"] == 0
        and subsection_audit["missing_citations"] == 0
    )

    all_section_87_pass = all(
        section_87_audit.values()
    )

    if (
        all_general_pass
        and all_subsection_pass
        and all_section_87_pass
    ):

        print(
            "Structural audit: PASS — SUBJECT TO LEGAL REVIEW"
        )

    else:

        print("Structural audit: REVIEW REQUIRED")


if __name__ == "__main__":
    main()