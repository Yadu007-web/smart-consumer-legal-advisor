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
    "grounded_generation_v6_4"
)

OUTPUT_PATH = OUTPUT_DIR / "grounded_generation_result_v6_4.json"

OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL = "qwen3.5:4b"

QUESTION = (
    "Explain the difference between an ordinary defective-goods "
    "complaint and a product liability action under the Consumer "
    "Protection Act, 2019."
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
# SUBSECTION CITATION MAP
# ============================================================

SUBSECTION_MAP = {}

for label in [
    "Section 39(1)(a)",
    "Section 39(1)(b)",
    "Section 39(1)(c)",
]:
    SUBSECTION_MAP[label] = "CPA_2019_S039_C01"

for label in [
    "Section 39(1)(d)",
    "Section 39(1)(e)",
    "Section 39(1)(f)",
]:
    SUBSECTION_MAP[label] = "CPA_2019_S039_C02"

for label in [
    "Section 39(1)(g)",
    "Section 39(1)(h)",
    "Section 39(1)(i)",
    "Section 39(1)(j)",
]:
    SUBSECTION_MAP[label] = "CPA_2019_S039_C03"

for label in [
    "Section 39(1)(k)",
    "Section 39(1)(l)",
    "Section 39(1)(m)",
    "Section 39(1)(n)",
]:
    SUBSECTION_MAP[label] = "CPA_2019_S039_C04"

SUBSECTION_MAP.update({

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
})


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

    print("Loading integrated knowledge base...")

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
            "Missing evidence chunks:\n"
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

        "All evidence text nonempty":
            all(
                isinstance(record.get("text"), str)
                and record["text"].strip()
                for record in evidence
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
# SELECT EVIDENCE FOR EACH STAGE
# ============================================================

def select_stage_evidence(evidence, stage):

    if stage == "A":

        selected_ids = (
            SECTION_2_IDS
            + [
                "CPA_2019_S082",
                "CPA_2019_S083",
                "CPA_2019_S084",
                "CPA_2019_S085",
                "CPA_2019_S086__V2EMB01",
                "CPA_2019_S086__V2EMB02",
            ]
        )

    elif stage == "B":

        selected_ids = (
            SECTION_39_IDS
            + [
                "CPA_2019_S087__V2EMB01",
                "CPA_2019_S087__V2EMB02",
            ]
        )

    else:
        raise ValueError("Unknown generation stage.")

    lookup = {
        get_chunk_id(record): record
        for record in evidence
    }

    return [
        lookup[chunk_id]
        for chunk_id in selected_ids
    ]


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
# STAGE A PROMPT
# ============================================================

def build_stage_a_prompt(context):

    return f"""
You are an Indian consumer-law information assistant.

Answer using ONLY the statutory evidence supplied below.

This is STAGE A of a two-stage answer.
Do not discuss Section 39 remedies or Section 87 exceptions.
Those will be generated separately.

QUESTION:

{QUESTION}


============================================================
1. ORDINARY DEFECTIVE-GOODS COMPLAINT
============================================================

Explain Section 2(6).

Include:
- Unfair contract, unfair trade practice and restrictive trade practice.
- Defective goods.
- Deficient services.
- Overcharging.
- Hazardous goods and services.
- Product liability action claims.

Cite the relevant three Section 2(6) chunks.

Use:
[CPA_2019_S002_D006_C01]
[CPA_2019_S002_D006_C02]
[CPA_2019_S002_D006_C03]


============================================================
2. PRODUCT LIABILITY ACTION
============================================================

Explain Section 2(34) and Section 2(35) separately.

Section 2(34):
Explain the statutory definition of product liability.

Cite:
[CPA_2019_S002_D034_C01]

Section 2(35):
Explain the statutory definition of product liability action.

Cite:
[CPA_2019_S002_D035_C01]

Explain the distinction between an ordinary complaint
and a product liability action.

An ordinary defective-goods complaint does not
automatically require personal injury or damage
to other property.

A product liability action requires statutory harm.


============================================================
3. DEFECT AND HARM
============================================================

Explain Section 2(10).

Include faults, imperfections or shortcomings in
quality, quantity, potency, purity or standard.

Include standards required by law, contract
(express or implied), or claimed by the trader.

Cite:
[CPA_2019_S002_D010_C01]

Explain Section 2(22).

Include all four categories:
- Damage to property other than the product itself.
- Personal injury, illness or death.
- Mental agony or emotional distress attendant to
  personal injury, illness or damage to property.
- Loss of consortium or services, or other loss
  resulting from the specified harm.

Include the exclusions:
- Harm to the product itself.
- Damage to property on account of breach of
  warranty conditions.
- Commercial or economic loss, including direct,
  incidental or consequential loss.

Do not present mental agony or loss of consortium
as unrestricted standalone categories.

Cite:
[CPA_2019_S002_D022_C01]


============================================================
4. SECTIONS 82 AND 83
============================================================

Explain Section 82 and cite:
[CPA_2019_S082]

Explain Section 83 and cite:
[CPA_2019_S083]

Explain that product liability action may be brought
against a manufacturer, product service provider
or product seller, as applicable.


============================================================
5. MANUFACTURER LIABILITY — SECTION 84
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

A manufacturer remains liable even if it proves
that it was not negligent or fraudulent in making
the express warranty.

Do not overgeneralise this provision.

Cite [CPA_2019_S084].


============================================================
6. PRODUCT SERVICE PROVIDER — SECTION 85
============================================================

Do not explain Section 85 in this stage.
It will be explained in Stage B.


============================================================
7. PRODUCT SELLER LIABILITY — SECTION 86
============================================================

Write exactly five separate bullets.

Use these exact labels:

Section 86(a)
Section 86(b)
Section 86(c)
Section 86(d)
Section 86(e)

Explain each statutory condition faithfully.

Section 86(d) must include:
- Manufacturer identity is unknown.
- Notice, process or warrant cannot be effected.
- Manufacturer is not subject to Indian law.
- An order cannot be enforced against the manufacturer.

Section 86(e) must include reasonable care
and proximate cause.

Citation mapping:

(a)-(d):
[CPA_2019_S086__V2EMB01]

(e):
[CPA_2019_S086__V2EMB02]

Do not cite the Section 86 parent ID.


============================================================
8. PRACTICAL EXAMPLES
============================================================

Give two short illustrations:

1. A defective product that causes no personal
   injury or damage to other property.

2. A defective product that causes personal injury
   or damage to other property.

Clearly identify them as illustrations, not
guaranteed legal outcomes.


============================================================
CITATION RULES
============================================================

Every important statutory explanation must have
its citation on the same paragraph or bullet.

Use only the supplied chunk IDs.

Do not invent citations.

Do not cite a source that does not support
the specific statement.


============================================================
RESPONSE FORMAT
============================================================

Use these headings:

1. Ordinary Defective-Goods Complaint
2. Product Liability Action
3. Meaning of Defect and Harm
4. Main Legal Differences
5. Manufacturer Liability
6. Product Seller Liability
7. Practical Examples

Keep the answer complete but concise.

Do not discuss Section 39 or Section 87.


============================================================
SUPPLIED STATUTORY EVIDENCE
============================================================

{context}
"""


# ============================================================
# STAGE B PROMPT
# ============================================================

def build_stage_b_prompt(context):

    return f"""
You are an Indian consumer-law information assistant.

Answer using ONLY the statutory evidence supplied below.

This is STAGE B of a two-stage answer.

Do not repeat the definitions or explanations
of Sections 2, 82, 83, 84 or 86.

Focus only on Section 85, Section 39,
Section 87 and practical examples.


============================================================
1. PRODUCT SERVICE PROVIDER LIABILITY — SECTION 85
============================================================

Explain all four grounds:

(a) Faulty, imperfect, deficient or inadequate service.

(b) Omission, commission, negligence or conscious
    withholding of information which caused harm.

(c) Failure to issue adequate instructions or warnings.

(d) Failure to conform to express warranty or
    contract terms.

Cite [CPA_2019_S085].

Every important explanation must include this citation.


============================================================
2. REMEDIES UNDER SECTION 39
============================================================

Write exactly fourteen separate bullets.

Use these exact labels:

Section 39(1)(a)
Section 39(1)(b)
Section 39(1)(c)
Section 39(1)(d)
Section 39(1)(e)
Section 39(1)(f)
Section 39(1)(g)
Section 39(1)(h)
Section 39(1)(i)
Section 39(1)(j)
Section 39(1)(k)
Section 39(1)(l)
Section 39(1)(m)
Section 39(1)(n)

Preserve the statutory meaning.

Important:

(g) Must include both unfair trade practice
    and restrictive trade practice.

(k) Must include the minimum of 25% of the value
    of defective goods sold OR services provided
    to the relevant consumers.

Citation mapping:

(a)-(c):
[CPA_2019_S039_C01]

(d)-(f):
[CPA_2019_S039_C02]

(g)-(j):
[CPA_2019_S039_C03]

(k)-(n):
[CPA_2019_S039_C04]

Every bullet must contain its correct citation
on the same line.

Do not cite C01 for all fourteen remedies.


============================================================
3. EXCEPTIONS UNDER SECTION 87
============================================================

Write exactly six separate bullets.

Use these exact labels:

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

Do not present these subsection exceptions as
unrestricted exceptions to every manufacturer claim.

Section 87(1):

Explain the specified misuse, alteration or
modification condition concerning a product seller.

Do not say that merely ignoring a warning label
automatically establishes misuse.

Section 87(2)(a)-(d):

Explain each statutory condition accurately.

Section 87(2)(d):

Preserve the qualification that the prescription
drug had NOT been prescribed by a medical practitioner.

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

Every bullet must contain its correct citation
on the same line.

Do not cite Section 87 parent ID.


============================================================
4. PRACTICAL EXAMPLES
============================================================

Give three short illustrations:

1. Service provider liability under Section 85.

2. Product seller alteration or modification
   under Section 86(b).

3. A situation illustrating the limited scope
   of Section 87(1).

Do not use ignoring a warning label as automatic
proof of misuse.

Do not guarantee a legal outcome.

Clearly label all examples as illustrations.


============================================================
CITATION RULES
============================================================

Every important statutory explanation must have
a citation on the same paragraph or bullet.

Use only the supplied chunk IDs.

Do not invent citations.

Do not cite a source that does not support
the specific statement.


============================================================
RESPONSE FORMAT
============================================================

Use these headings:

1. Product Service Provider Liability
2. Remedies under Section 39
3. Exceptions under Section 87
4. Practical Examples

Keep the answer complete but concise.


============================================================
SUPPLIED STATUTORY EVIDENCE
============================================================

{context}
"""


# ============================================================
# OLLAMA GENERATION
# ============================================================

def generate_stage(stage, prompt):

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
            "num_predict": 3500,
        },
    }

    print("\nGenerating Stage", stage, "...")

    start = time.time()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=600,
    )

    response.raise_for_status()

    result = response.json()

    elapsed = time.time() - start

    message = result.get("message", {})

    answer = message.get("content", "")

    if not answer.strip():
        raise ValueError(
            f"Stage {stage} returned an empty answer."
        )

    token_count = result.get("eval_count", 0)

    speed = (
        token_count / elapsed
        if elapsed > 0 and token_count
        else None
    )

    return {

        "stage": stage,

        "answer": answer,

        "generated_tokens": token_count,

        "elapsed_seconds": round(elapsed, 2),

        "tokens_per_second": (
            round(speed, 2)
            if speed is not None
            else None
        ),
    }


# ============================================================
# CITATION EXTRACTION
# ============================================================

def extract_citations(text):

    return re.findall(
        r"\[([A-Z0-9_]+)\]",
        text
    )


def check_expected_citation(text, expected_id):

    return expected_id in extract_citations(text)


# ============================================================
# BULLET AUDIT
# ============================================================

def find_labelled_bullet(answer, label):

    escaped = re.escape(label)

    pattern = (
        r"^\s*[-*]\s+"
        r"\**\s*"
        + escaped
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


def audit_subsections(answer, labels):

    results = {}

    for label in labels:

        expected_id = SUBSECTION_MAP[label]

        bullets = find_labelled_bullet(
            answer,
            label
        )

        found = {
            citation
            for bullet in bullets
            for citation in extract_citations(bullet)
        }

        passed = (
            len(bullets) == 1
            and expected_id in found
        )

        results[label] = {

            "status": "PASS" if passed else "FAIL",

            "bullet_count": len(bullets),

            "expected_citation": expected_id,

            "found_citations": sorted(found),
        }

    return results


# ============================================================
# COMPLETE AUDIT
# ============================================================

def run_audit(stage_a, stage_b, evidence):

    answer_a = stage_a["answer"]
    answer_b = stage_b["answer"]

    combined = answer_a + "\n\n" + answer_b

    evidence_ids = {
        get_chunk_id(record)
        for record in evidence
    }

    citations = set(
        extract_citations(combined)
    )

    invalid_citations = sorted(
        citations - evidence_ids
    )

    checks = {}

    # --------------------------------------------------------
    # General citation integrity
    # --------------------------------------------------------

    checks["At least one citation"] = bool(citations)

    checks["All citation IDs supplied"] = (
        len(invalid_citations) == 0
    )

    # --------------------------------------------------------
    # Section 2 citation coverage
    # --------------------------------------------------------

    for label, expected_ids in SECTION_2_MAP.items():

        present = any(
            citation in citations
            for citation in expected_ids
        )

        checks[f"{label} citation"] = present

    # --------------------------------------------------------
    # Sections 82-85
    # --------------------------------------------------------

    for section, expected_id in {

        "Section 82": "CPA_2019_S082",
        "Section 83": "CPA_2019_S083",
        "Section 84": "CPA_2019_S084",
        "Section 85": "CPA_2019_S085",

    }.items():

        checks[f"{section} citation"] = (
            expected_id in citations
        )

    # --------------------------------------------------------
    # Section 39, Section 86 and Section 87
    # --------------------------------------------------------

    subsection_labels = list(
        SUBSECTION_MAP.keys()
    )

    subsection_results = audit_subsections(
        combined,
        subsection_labels
    )

    for label, result in subsection_results.items():

        checks[f"{label} bullet and citation"] = (
            result["status"] == "PASS"
        )

    # --------------------------------------------------------
    # Specific legal wording checks
    # --------------------------------------------------------

    checks["Section 87(2)(d) drug qualification"] = (
        bool(re.search(
            r"prescription drug"
            r".{0,200}"
            r"not been prescribed by a medical practitioner",
            answer_b,
            re.IGNORECASE | re.DOTALL
        ))
        or
        bool(re.search(
            r"prescription drug"
            r".{0,200}"
            r"not prescribed by a medical practitioner",
            answer_b,
            re.IGNORECASE | re.DOTALL
        ))
    )

    checks["Section 39(1)(g) restrictive trade practice"] = (
        bool(re.search(
            r"Section\s+39\s*\(\s*1\s*\)\s*\(\s*g\s*\)"
            r".{0,500}"
            r"restrictive trade practice",
            answer_b,
            re.IGNORECASE | re.DOTALL
        ))
    )

    checks["Section 39(1)(k) services provided"] = (
        bool(re.search(
            r"Section\s+39\s*\(\s*1\s*\)\s*\(\s*k\s*\)"
            r".{0,500}"
            r"services provided",
            answer_b,
            re.IGNORECASE | re.DOTALL
        ))
    )

    checks["Section 85 conscious withholding"] = (
        "conscious withholding" in answer_b.lower()
    )

    checks["Section 86(d) enforcement condition"] = (
        bool(re.search(
            r"Section\s+86\s*\(\s*d\s*\)"
            r".{0,600}"
            r"enforced",
            answer_a,
            re.IGNORECASE | re.DOTALL
        ))
    )

    checks["No automatic warning-label misuse claim"] = (
        not bool(re.search(
            r"ignoring the warning label "
            r"automatically establishes misuse",
            combined,
            re.IGNORECASE
        ))
    )

    # --------------------------------------------------------
    # Stage completeness checks
    # --------------------------------------------------------

    checks["Stage A has product liability explanation"] = (
        "Product Liability Action" in answer_a
    )

    checks["Stage A has manufacturer liability"] = (
        "Manufacturer Liability" in answer_a
        or "Section 84" in answer_a
    )

    checks["Stage B has Section 39 remedies"] = (
        "Section 39" in answer_b
    )

    checks["Stage B has Section 87 exceptions"] = (
        "Section 87" in answer_b
    )

    checks["Stage B has practical examples"] = (
        "Practical Examples" in answer_b
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    passed = sum(checks.values())

    print("\n" + "=" * 70)
    print("V6.4 TWO-STAGE AUDIT")
    print("=" * 70)

    for name, result in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if result else 'FAIL'}"
        )

    print("\nChecks passed:", passed)
    print("Total checks:", len(checks))

    print("\nSubsection audit:")

    for label, result in subsection_results.items():

        print(
            label,
            result["status"],
            result["found_citations"]
        )

    return {

        "checks": checks,

        "passed": passed,

        "total": len(checks),

        "invalid_citations": invalid_citations,

        "subsection_results": subsection_results,

        "verdict": (
            "STRUCTURAL_PASS_REVIEW_REQUIRED"
            if passed == len(checks)
            else "REVIEW_REQUIRED"
        ),
    }


# ============================================================
# SAVE RESULT
# ============================================================

def save_result(
    evidence,
    evidence_audit,
    stage_a,
    stage_b,
    audit,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    combined_answer = (
        stage_a["answer"]
        + "\n\n"
        + stage_b["answer"]
    )

    result = {

        "version": "grounded_generation_v6_4",

        "model": MODEL,

        "question": QUESTION,

        "generation_method": "two_stage",

        "evidence_count": len(evidence),

        "evidence_ids": [
            get_chunk_id(record)
            for record in evidence
        ],

        "evidence_audit": evidence_audit,

        "stage_a": stage_a,

        "stage_b": stage_b,

        "combined_answer": combined_answer,

        "audit": audit,

        "limitations": [

            "Structural checks do not establish legal accuracy.",

            "Citation presence does not prove that a citation "
            "supports its associated statement.",

            "Automated wording checks do not replace legal review.",

            "Human source-level review remains necessary.",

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

    print("\nSaved result:")
    print(OUTPUT_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    evidence = load_evidence()

    evidence_audit = audit_evidence(
        evidence
    )

    # --------------------------------------------------------
    # STAGE A
    # --------------------------------------------------------

    evidence_a = select_stage_evidence(
        evidence,
        "A"
    )

    print("\nStage A evidence:", len(evidence_a))

    context_a = build_context(
        evidence_a
    )

    prompt_a = build_stage_a_prompt(
        context_a
    )

    stage_a = generate_stage(
        "A",
        prompt_a
    )

    print("\n" + "=" * 70)
    print("STAGE A ANSWER")
    print("=" * 70)

    print(stage_a["answer"])

    # --------------------------------------------------------
    # STAGE B
    # --------------------------------------------------------

    evidence_b = select_stage_evidence(
        evidence,
        "B"
    )

    print("\nStage B evidence:", len(evidence_b))

    context_b = build_context(
        evidence_b
    )

    prompt_b = build_stage_b_prompt(
        context_b
    )

    stage_b = generate_stage(
        "B",
        prompt_b
    )

    print("\n" + "=" * 70)
    print("STAGE B ANSWER")
    print("=" * 70)

    print(stage_b["answer"])

    # --------------------------------------------------------
    # COMBINED AUDIT
    # --------------------------------------------------------

    audit = run_audit(
        stage_a,
        stage_b,
        evidence
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    save_result(
        evidence,
        evidence_audit,
        stage_a,
        stage_b,
        audit,
    )

    print("\n" + "=" * 70)
    print("V6.4 COMPLETE")
    print("=" * 70)

    print("Model:", MODEL)

    print("Stage A tokens:", stage_a["generated_tokens"])
    print("Stage B tokens:", stage_b["generated_tokens"])

    print(
        "Total generated tokens:",
        stage_a["generated_tokens"]
        + stage_b["generated_tokens"]
    )

    print(
        "Audit:",
        audit["passed"],
        "/",
        audit["total"]
    )

    print("Verdict:", audit["verdict"])


if __name__ == "__main__":
    main()