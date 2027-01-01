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
    "grounded_generation_v6_3"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "grounded_generation_result_v6_3.json"
)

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

EXPECTED_IDS = (
    SECTION_2_IDS
    + SECTION_39_IDS
    + OTHER_IDS
)


# ============================================================
# APPROVED SUBSECTION CITATION MAP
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
# SECTION 2 CITATION MAP
# ============================================================

SECTION_2_MAP = {

    "Section 2(6)": [
        "CPA_2019_S002_D006_C01",
        "CPA_2019_S002_D006_C02",
        "CPA_2019_S002_D006_C03",
    ],

    "Section 2(10)": [
        "CPA_2019_S002_D010_C01",
    ],

    "Section 2(22)": [
        "CPA_2019_S002_D022_C01",
    ],

    "Section 2(34)": [
        "CPA_2019_S002_D034_C01",
    ],

    "Section 2(35)": [
        "CPA_2019_S002_D035_C01",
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

    with open(
        KB_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        records = json.load(f)

    lookup = {}

    for record in records:

        chunk_id = get_chunk_id(record)

        if chunk_id:
            lookup[chunk_id] = record

    missing = [
        x for x in EXPECTED_IDS
        if x not in lookup
    ]

    if missing:

        raise ValueError(
            "Missing evidence:\n"
            + "\n".join(missing)
        )

    return [
        lookup[x]
        for x in EXPECTED_IDS
    ]


# ============================================================
# EVIDENCE AUDIT
# ============================================================

def audit_evidence(evidence):

    ids = [
        get_chunk_id(x)
        for x in evidence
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

        "All evidence text nonempty":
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

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if not all(checks.values()):
        raise ValueError("Evidence audit failed.")

    print("\nEvidence chunks:", len(evidence))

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
# PROMPT
# ============================================================

def build_prompt(context):

    return f"""
You are an Indian consumer-law information assistant.

Use ONLY the statutory evidence supplied below.

Do not invent legal provisions, statutory wording,
legal conditions, or citation IDs.

Do not guarantee legal outcomes.

QUESTION:

{QUESTION}


============================================================
1. STATUTORY DEFINITIONS
============================================================

Explain the following definitions accurately.

Section 2(6) — Complaint

Include the relevant categories:
- Unfair contract, unfair trade practice or restrictive trade practice.
- Defective goods.
- Deficient services.
- Overcharging.
- Hazardous goods or services.
- Product liability action claims.

Cite the relevant Section 2(6) chunks.

Section 2(10) — Defect

Explain that the statutory definition covers faults,
imperfections or shortcomings in quality, quantity,
potency, purity or standard.

Include standards required by law, contract, express
or implied, and standards claimed by the trader.

Cite [CPA_2019_S002_D010_C01].

Section 2(22) — Harm

Explain all four statutory categories.

IMPORTANT:

- Damage to property other than the product itself.
- Personal injury, illness or death.
- Mental agony or emotional distress attendant to
  personal injury, illness or damage to property.
- Loss of consortium or services, or other loss
  resulting from the specified harm.

Explain the statutory exclusions:
- Harm to the product itself.
- Damage to property on account of breach of warranty
  conditions.
- Commercial or economic loss, including direct,
  incidental or consequential loss relating thereto.

Do not describe mental agony or loss of consortium
as unrestricted standalone categories.

Cite [CPA_2019_S002_D022_C01].

Section 2(34) — Product liability

Explain the statutory definition faithfully.

Do not silently expand or rewrite its wording.

Cite [CPA_2019_S002_D034_C01].

Section 2(35) — Product liability action

Explain that it means a complaint filed by a person
before the District, State or National Commission
claiming compensation for harm caused to that person.

Cite [CPA_2019_S002_D035_C01].


============================================================
2. ORDINARY COMPLAINT VS PRODUCT LIABILITY
============================================================

Explain the difference.

An ordinary defective-goods complaint does not
automatically require personal injury or damage
to other property.

A product liability action requires statutory harm.

Do not imply that every defect automatically
establishes product liability.

Explain Sections 82 and 83 with citations:

[CPA_2019_S082]
[CPA_2019_S083]


============================================================
3. MANUFACTURER LIABILITY — SECTION 84
============================================================

Explain all five grounds under Section 84(1):

(a) Manufacturing defect.
(b) Defective design.
(c) Deviation from manufacturing specifications.
(d) Failure to conform to express warranty.
(e) Failure to provide adequate instructions for
    correct usage or warnings regarding improper
    or incorrect usage.

Explain Section 84(2) separately.

A manufacturer can remain liable even if it proves
that it was not negligent or fraudulent in making
the express warranty.

Do not overgeneralise this provision.

Cite [CPA_2019_S084].


============================================================
4. SERVICE PROVIDER LIABILITY — SECTION 85
============================================================

Explain all four grounds:

(a) Faulty, imperfect, deficient or inadequate service.
(b) Omission, commission, negligence or conscious
    withholding of information that caused harm.
(c) Failure to issue adequate instructions or warnings.
(d) Failure to conform to express warranty or
    contract terms.

Cite [CPA_2019_S085].


============================================================
5. PRODUCT SELLER LIABILITY — SECTION 86
============================================================

Write exactly five separate bullets.

Use these exact labels:

Section 86(a)
Section 86(b)
Section 86(c)
Section 86(d)
Section 86(e)

Explain the statutory conditions faithfully.

For Section 86(d), include all relevant alternatives:
- Manufacturer identity is unknown.
- Notice, process or warrant cannot be effected.
- Manufacturer is not subject to Indian law.
- An order cannot be enforced against the manufacturer.

For Section 86(e), explain the reasonable-care and
proximate-cause requirements.

Citation mapping:

(a)-(d):
[CPA_2019_S086__V2EMB01]

(e):
[CPA_2019_S086__V2EMB02]

Do not cite the Section 86 parent ID.


============================================================
6. SECTION 39 REMEDIES
============================================================

Write exactly fourteen separate bullets.

Use all labels from:

Section 39(1)(a)
through
Section 39(1)(n).

Preserve the statutory meaning.

IMPORTANT CORRECTIONS:

(g) Must include unfair trade practice AND
    restrictive trade practice.

(k) Must include the minimum of 25% of the value
    of defective goods sold OR services provided
    to the relevant consumers.

Do not change the meaning of any remedy.

Citation mapping:

(a)-(c): [CPA_2019_S039_C01]

(d)-(f): [CPA_2019_S039_C02]

(g)-(j): [CPA_2019_S039_C03]

(k)-(n): [CPA_2019_S039_C04]

Do not cite C01 as a general citation for all remedies.


============================================================
7. SECTION 87 EXCEPTIONS
============================================================

Write exactly six separate bullets.

Use:

Section 87(1)
Section 87(2)(a)
Section 87(2)(b)
Section 87(2)(c)
Section 87(2)(d)
Section 87(3)

Important:

Section 87(2) applies to product liability actions
based on failure to provide adequate warnings
or instructions.

Do not present the subsection exceptions as
unrestricted exceptions to every manufacturer claim.

Section 87(1):

Explain the specified product misuse, alteration
or modification condition concerning a product seller.

Do not say that merely ignoring a warning label
automatically establishes misuse.

Section 87(2)(d):

Preserve the exact qualification:

The prescription drug had NOT been prescribed
by a medical practitioner.

Section 87(3):

Restrict the explanation to failure to instruct
or warn about dangers that are obvious, commonly
known, or ought to have been known considering
the product's characteristics.

Citation mapping:

87(1), 87(2)(a), 87(2)(b):
[CPA_2019_S087__V2EMB01]

87(2)(c), 87(2)(d), 87(3):
[CPA_2019_S087__V2EMB02]

Do not cite the Section 87 parent ID.


============================================================
8. PRACTICAL EXAMPLES
============================================================

Give three examples:

1. Ordinary defective-goods complaint without
   personal injury.

2. Product liability involving personal injury
   or damage to other property.

3. Product seller liability involving alteration
   or modification.

Give a separate cautious explanation of Section 87(1).

Do not use ignoring a warning label as automatic
proof of misuse.

Clearly identify examples as illustrations,
not guaranteed legal outcomes.


============================================================
9. CITATION RULES
============================================================

Every important statutory explanation must contain
a citation on the same paragraph or bullet.

Use only supplied IDs.

Section 2(6):

[CPA_2019_S002_D006_C01]
[CPA_2019_S002_D006_C02]
[CPA_2019_S002_D006_C03]

Section 2(10):

[CPA_2019_S002_D010_C01]

Section 2(22):

[CPA_2019_S002_D022_C01]

Section 2(34):

[CPA_2019_S002_D034_C01]

Section 2(35):

[CPA_2019_S002_D035_C01]

Section 82:

[CPA_2019_S082]

Section 83:

[CPA_2019_S083]

Section 84:

[CPA_2019_S084]

Section 85:

[CPA_2019_S085]

Use the approved subsection mappings above.

Never invent a citation.

Never cite a source that does not support
the specific legal statement.


============================================================
10. RESPONSE FORMAT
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

Include citations throughout.

Finish with a short caution that outcomes depend
on the facts and evidence of each case.


============================================================
FINAL SELF-CHECK
============================================================

Before responding:

- Section 2(6) citation included.
- Section 2(10) citation included.
- Section 2(22) citation included.
- Section 2(34) citation included.
- Section 2(35) citation included.
- Sections 82 and 83 cited.
- Section 84 cited.
- Section 85 cited.
- All five Section 86 bullets cited correctly.
- All fourteen Section 39 bullets cited correctly.
- All six Section 87 bullets cited correctly.
- Section 86(d) enforcement condition included.
- Section 85 conscious withholding included.
- Section 39(1)(g) includes restrictive trade practices.
- Section 39(1)(k) includes services provided.
- Section 87(2)(d) qualification preserved.
- No automatic misuse conclusion.
- No unsupported legal claims.

If evidence does not support a statement,
omit the statement rather than inventing it.


============================================================
SUPPLIED STATUTORY EVIDENCE
============================================================

{context}
"""


# ============================================================
# GENERATION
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

    print("\nGenerating V6.3 answer...")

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

        raise ValueError(
            "Ollama returned an empty answer."
        )

    token_count = result.get("eval_count", 0)

    speed = (
        token_count / elapsed
        if elapsed > 0 and token_count
        else None
    )

    return answer, token_count, elapsed, speed


# ============================================================
# AUDIT HELPERS
# ============================================================

def extract_citations(text):

    return re.findall(
        r"\[([A-Z0-9_]+)\]",
        text
    )


def find_bullet(answer, label):

    pattern = (
        r"^\s*[-*]\s+\**\s*"
        + re.escape(label)
        + r"\s*\**\s*:"
    )

    return [
        line.strip()
        for line in answer.splitlines()
        if re.search(
            pattern,
            line,
            re.IGNORECASE
        )
    ]


# ============================================================
# STRUCTURAL AUDIT
# ============================================================

def run_audit(answer, evidence):

    evidence_ids = {
        get_chunk_id(x)
        for x in evidence
    }

    citations = sorted(
        set(extract_citations(answer))
    )

    invalid = [
        x for x in citations
        if x not in evidence_ids
    ]

    checks = {}

    # --------------------------------------------------------
    # General citation validity
    # --------------------------------------------------------

    checks["All citation IDs supplied"] = (
        len(invalid) == 0
    )

    checks["Section 2(35) explicitly referenced"] = (
        bool(re.search(
            r"Section\s+2\s*\(\s*35\s*\)",
            answer,
            re.IGNORECASE
        ))
    )

    # --------------------------------------------------------
    # Section 2 citation coverage
    # --------------------------------------------------------

    for label, acceptable_ids in SECTION_2_MAP.items():

        lines = [
            line
            for line in answer.splitlines()
            if re.search(
                re.escape(label),
                line,
                re.IGNORECASE
            )
        ]

        found = {
            citation
            for line in lines
            for citation in extract_citations(line)
        }

        checks[f"{label} citation"] = (
            any(x in found for x in acceptable_ids)
        )

    # --------------------------------------------------------
    # Sections 82-85 citation coverage
    # --------------------------------------------------------

    for section, expected_id in {

        "Section 82": "CPA_2019_S082",
        "Section 83": "CPA_2019_S083",
        "Section 84": "CPA_2019_S084",
        "Section 85": "CPA_2019_S085",

    }.items():

        lines = [
            line
            for line in answer.splitlines()
            if re.search(
                re.escape(section),
                line,
                re.IGNORECASE
            )
        ]

        found = {
            citation
            for line in lines
            for citation in extract_citations(line)
        }

        checks[f"{section} citation"] = (
            expected_id in found
        )

    # --------------------------------------------------------
    # Subsection citation coverage
    # --------------------------------------------------------

    subsection_results = {}

    for label, expected_id in SUBSECTION_MAP.items():

        lines = find_bullet(
            answer,
            label
        )

        found = {
            citation
            for line in lines
            for citation in extract_citations(line)
        }

        passed = (
            bool(lines)
            and expected_id in found
        )

        subsection_results[label] = {

            "status": (
                "PASS" if passed else "FAIL"
            ),

            "expected": expected_id,

            "found": sorted(found),
        }

        checks[f"{label} citation"] = passed

    # --------------------------------------------------------
    # Legal wording checks
    # --------------------------------------------------------

    checks["Section 87(2)(d) qualification"] = (
        bool(re.search(
            r"prescription drug"
            r".{0,150}"
            r"not been prescribed by a medical practitioner",
            answer,
            re.IGNORECASE
        ))
        or
        bool(re.search(
            r"prescription drug"
            r".{0,150}"
            r"not prescribed by a medical practitioner",
            answer,
            re.IGNORECASE
        ))
    )

    checks["Section 39(1)(g) restrictive trade practice"] = (
        bool(re.search(
            r"Section\s+39\s*\(\s*1\s*\)\s*\(\s*g\s*\)"
            r".{0,400}"
            r"restrictive trade practice",
            answer,
            re.IGNORECASE
        ))
    )

    checks["Section 39(1)(k) services provided"] = (
        bool(re.search(
            r"Section\s+39\s*\(\s*1\s*\)\s*\(\s*k\s*\)"
            r".{0,500}"
            r"services provided",
            answer,
            re.IGNORECASE
        ))
    )

    checks["Section 86(d) enforcement condition"] = (
        bool(re.search(
            r"Section\s+86\s*\(\s*d\s*\)"
            r".{0,600}"
            r"enforced",
            answer,
            re.IGNORECASE
        ))
    )

    checks["Section 85 conscious withholding"] = (
        bool(re.search(
            r"conscious withholding",
            answer,
            re.IGNORECASE
        ))
    )

    checks["No automatic label misuse assertion"] = (
        not bool(re.search(
            r"ignoring the warning label "
            r"automatically establishes misuse",
            answer,
            re.IGNORECASE
        ))
    )

    print("\n" + "=" * 65)
    print("V6.3 STRUCTURAL AND CONTENT AUDIT")
    print("=" * 65)

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    passed_count = sum(checks.values())

    print("\nChecks passed:", passed_count)
    print("Total checks:", len(checks))

    print("\nSubsection results:")

    for label, item in subsection_results.items():

        print(
            label,
            item["status"],
            item["found"]
        )

    return {

        "checks": checks,

        "passed": passed_count,

        "total": len(checks),

        "invalid_citations": invalid,

        "subsection_results": subsection_results,
    }


# ============================================================
# SAVE
# ============================================================

def save_result(
    evidence,
    evidence_audit,
    answer,
    audit,
    token_count,
    elapsed,
    speed,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {

        "version": "grounded_generation_v6_3",

        "model": MODEL,

        "question": QUESTION,

        "evidence_count": len(evidence),

        "evidence_ids": [
            get_chunk_id(x)
            for x in evidence
        ],

        "evidence_audit": evidence_audit,

        "answer": answer,

        "audit": audit,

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

            "Structural citation checks do not prove legal accuracy.",

            "Automated wording checks do not replace source review.",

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

    print("\nSaved:")
    print(OUTPUT_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    evidence = load_evidence()

    evidence_audit = audit_evidence(
        evidence
    )

    print("\nSELECTED EVIDENCE")

    for record in evidence:
        print(get_chunk_id(record))

    context = build_context(evidence)

    prompt = build_prompt(context)

    answer, token_count, elapsed, speed = (
        generate_answer(prompt)
    )

    print("\n" + "=" * 65)
    print("GROUNDED GENERATION V6.3 ANSWER")
    print("=" * 65)

    print(answer)

    audit = run_audit(
        answer,
        evidence
    )

    save_result(
        evidence,
        evidence_audit,
        answer,
        audit,
        token_count,
        elapsed,
        speed,
    )

    print("\n" + "=" * 65)
    print("V6.3 COMPLETE")
    print("=" * 65)

    print("Evidence:", len(evidence))
    print("Generated tokens:", token_count)

    if speed is not None:
        print(f"Speed: {speed:.2f} tokens/sec")

    if audit["passed"] == audit["total"]:

        print(
            "Structural audit: PASS — "
            "LEGAL REVIEW STILL REQUIRED"
        )

    else:

        print("Structural audit: REVIEW REQUIRED")


if __name__ == "__main__":
    main()