import json
import re
import time
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KB_PATH = (
    PROJECT_ROOT
    / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/knowledge_base/evaluation/grounded_generation_v3"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "grounded_generation_result_v3.json"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3.5:4b"

TEMPERATURE = 0.1
NUM_CTX = 8192

USER_QUESTION = (
    "Explain the difference between an ordinary defective-goods "
    "consumer complaint and a product liability action under the "
    "Consumer Protection Act, 2019. Explain the relevant definitions, "
    "legal requirements, remedies, liability and exceptions, with "
    "practical examples."
)


# ============================================================
# EXACT EVIDENCE SELECTION
# ============================================================

REQUIRED_IDS = {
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
    *{
        f"CPA_2019_S039_C{i:02d}"
        for i in range(1, 8)
    },

    # Product liability chapter
    *{
        f"CPA_2019_S{i:03d}"
        for i in range(82, 88)
    },
}


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

def load_evidence():

    print("Loading knowledge base...")

    with open(KB_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    record_map = {
        record["chunk_id"]: record
        for record in records
    }

    missing = REQUIRED_IDS - set(record_map)

    if missing:
        raise RuntimeError(
            "Required evidence chunks are missing:\n"
            + "\n".join(sorted(missing))
        )

    evidence = [
        record_map[chunk_id]
        for chunk_id in sorted(REQUIRED_IDS)
    ]

    return evidence


# ============================================================
# EVIDENCE AUDIT
# ============================================================

def audit_evidence(evidence):

    print("\n" + "=" * 65)
    print("EVIDENCE SELECTION AUDIT")
    print("=" * 65)

    ids = [x["chunk_id"] for x in evidence]

    checks = {
        "Unique chunk IDs": (
            len(ids) == len(set(ids))
        ),

        "All Section 2 definition chunks included": (
            all(
                x in ids
                for x in REQUIRED_IDS
                if "_S002_" in x
            )
        ),

        "All 7 Section 39 chunks included": (
            all(
                f"CPA_2019_S039_C{i:02d}" in ids
                for i in range(1, 8)
            )
        ),

        "Sections 82-87 included": (
            all(
                f"CPA_2019_S{i:03d}" in ids
                for i in range(82, 88)
            )
        ),

        "No split embedding children": (
            not any("__V2EMB" in x for x in ids)
        ),

        "All evidence has text": (
            all(
                bool(x.get("text", "").strip())
                for x in evidence
            )
        ),
    }

    for name, passed in checks.items():
        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(f"\nTotal evidence chunks: {len(evidence)}")

    if not all(checks.values()):
        raise RuntimeError(
            "Evidence audit failed."
        )

    print("\nSELECTED EVIDENCE")

    for record in evidence:
        print(
            record["chunk_id"],
            "|",
            record.get("chunk_type", "UNKNOWN")
        )

    return checks


# ============================================================
# BUILD GROUNDING CONTEXT
# ============================================================

def build_context(evidence):

    sections = []

    for record in evidence:

        chunk_id = record["chunk_id"]
        text = record["text"]

        sections.append(
            f"""
[EVIDENCE_ID: {chunk_id}]
SOURCE_TEXT:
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

USER QUESTION:
{USER_QUESTION}


MANDATORY LEGAL ACCURACY RULES
================================

1. SOURCE RESTRICTION

Use only the supplied evidence for legal claims.

Do not rely on remembered legal provisions or outside knowledge.

If the evidence does not establish something, explicitly say:

"The supplied statutory evidence does not establish this point."


2. EXACT STATUTORY REFERENCES

Never confuse a definition clause with a standalone section.

For example:

- Section 2(34) is a definition within Section 2.
- Section 2(35) is a definition within Section 2.
- Section 35 is a separate statutory provision.

These references are NOT interchangeable.

Always preserve the exact statutory reference.

Never convert Section 2(35) into Section 35.


3. EVIDENCE CITATIONS

Every important legal statement must include an evidence citation.

Use this exact format:

[CPA_2019_S002_D010_C01]

Only cite evidence IDs actually supplied below.

Do not invent evidence IDs.

Place citations immediately after the legal statement they support.

If multiple chunks support a statement, cite each relevant chunk.


4. NO UNSUPPORTED LEGAL CLAIMS

Do not invent:

- Statutory section numbers.
- Subsection numbers.
- Legal exceptions.
- Remedies.
- Liability conditions.
- Time limits.
- Court procedures.

Do not assume that a product defect automatically establishes
product liability.

Distinguish between a defect in the product and legally
recognised harm under the product-liability provisions.


5. SECTION 39 REMEDIES

Explain remedies only to the extent supported by the supplied
Section 39 evidence.

Do not suggest that every remedy is automatically available
in every complaint.

Distinguish the available statutory orders where the evidence
allows you to do so.


6. PRODUCT LIABILITY

Explain the difference between:

- Product liability.
- Product liability action.
- Manufacturer liability.
- Product service provider liability.
- Product seller liability.

Do not oversimplify the conditions for seller liability.

Do not turn a specific exception into a general exception.


7. SECTION 87

Explain the exceptions only within the scope of the relevant
subsections.

Do not merge the exceptions applicable to product sellers
with those applicable to manufacturers.

If the supplied text does not support a detailed explanation
of an exception, identify that limitation.


8. CITATION DISCIPLINE

Before giving a statutory reference, verify that it appears
in the supplied evidence.

Do not cite a section merely because it sounds relevant.

If you cannot verify the exact provision, omit the reference
and state that the provision requires verification.


RESPONSE STRUCTURE
==================

1. Meaning of an ordinary defective-goods complaint.
2. Meaning of a product liability action.
3. Meaning of defect and harm.
4. Main legal differences.
5. Manufacturer, service provider and seller liability.
6. Remedies under Section 39.
7. Exceptions under Section 87.
8. Practical examples.
9. Relevant statutory references.
10. Important limitations.

Use a comparison table for the main differences.

Use clear language suitable for an ordinary Indian consumer.

Do not provide a guarantee of legal success.

Do not pretend to be a lawyer.


STATUTORY EVIDENCE
==================

{context}


Now answer the user's question.
"""


# ============================================================
# OLLAMA GENERATION
# ============================================================

def generate_answer(prompt):

    print("\nGenerating answer with Qwen 3.5 4B...")

    payload = {
        "model": MODEL_NAME,

        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],

        "stream": False,

        "think": False,

        "options": {
            "temperature": TEMPERATURE,
            "num_ctx": NUM_CTX
        }
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    start = time.time()

    try:
        with urllib.request.urlopen(
            request,
            timeout=600
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not connect to Ollama: {exc}"
        )

    elapsed = time.time() - start

    answer = result.get(
        "message", {}
    ).get("content", "")

    if not answer.strip():
        raise RuntimeError(
            "Ollama returned an empty answer."
        )

    tokens = result.get(
        "eval_count", 0
    )

    speed = (
        tokens / elapsed
        if elapsed > 0 and tokens
        else 0
    )

    return answer, result, elapsed, tokens, speed


# ============================================================
# AUTOMATIC CITATION AUDIT
# ============================================================

def audit_citations(answer, evidence):

    print("\n" + "=" * 65)
    print("AUTOMATIC CITATION AUDIT")
    print("=" * 65)

    supplied_ids = {
        x["chunk_id"]
        for x in evidence
    }

    cited_ids = set(
        re.findall(
            r"\[([A-Z0-9_]+)\]",
            answer
        )
    )

    invalid_ids = cited_ids - supplied_ids

    valid_ids = cited_ids & supplied_ids

    checks = {
        "At least one evidence citation": (
            len(cited_ids) > 0
        ),

        "All cited evidence IDs supplied": (
            len(invalid_ids) == 0
        ),
    }

    for name, passed in checks.items():
        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(f"\nUnique citations found: {len(cited_ids)}")
    print(f"Valid citations: {len(valid_ids)}")

    if invalid_ids:
        print("\nINVALID CITATIONS:")
        for item in sorted(invalid_ids):
            print(item)

    if valid_ids:
        print("\nVALID CITATIONS:")
        for item in sorted(valid_ids):
            print(item)

    # Identify statutory references for manual verification.
    statutory_refs = sorted(
        set(
            re.findall(
                r"\bSections?\s+\d+(?:\(\d+\))?"
                r"(?:\([a-zA-Z0-9]+\))?",
                answer,
                flags=re.IGNORECASE
            )
        )
    )

    print("\nSTATUTORY REFERENCES FOUND:")

    for ref in statutory_refs:
        print("-", ref)

    print(
        "\nNOTE: Citation-ID validation checks whether the "
        "referenced chunks were supplied. It does NOT prove "
        "that each legal statement is correctly supported "
        "by its cited chunk."
    )

    return {
        "checks": checks,
        "cited_ids": sorted(cited_ids),
        "valid_ids": sorted(valid_ids),
        "invalid_ids": sorted(invalid_ids),
        "statutory_references": statutory_refs,
        "all_checks_pass": all(checks.values())
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    evidence,
    answer,
    evidence_audit,
    citation_audit,
    raw_result,
    elapsed,
    tokens,
    speed
):

    output = {
        "version": "grounded_generation_v3",

        "timestamp": datetime.now().isoformat(),

        "model": MODEL_NAME,

        "question": USER_QUESTION,

        "configuration": {
            "temperature": TEMPERATURE,
            "num_ctx": NUM_CTX,
            "think": False
        },

        "evidence_count": len(evidence),

        "evidence_ids": [
            x["chunk_id"]
            for x in evidence
        ],

        "evidence_audit": evidence_audit,

        "citation_audit": citation_audit,

        "answer": answer,

        "generation_metrics": {
            "elapsed_seconds": round(elapsed, 2),
            "generated_tokens": tokens,
            "tokens_per_second": round(speed, 2)
        },

        "ollama_done_reason": raw_result.get(
            "done_reason"
        )
    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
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

    print("=" * 65)
    print("GROUNDED GENERATION V3")
    print("=" * 65)

    evidence = load_evidence()

    evidence_audit = audit_evidence(
        evidence
    )

    context = build_context(
        evidence
    )

    prompt = build_prompt(
        context
    )

    answer, raw_result, elapsed, tokens, speed = (
        generate_answer(prompt)
    )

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
        answer,
        evidence_audit,
        citation_audit,
        raw_result,
        elapsed,
        tokens,
        speed
    )

    print("\n" + "=" * 65)
    print("GENERATION COMPLETE")
    print("=" * 65)

    print("Evidence chunks:", len(evidence))
    print("Generated tokens:", tokens)
    print("Generation speed:", round(speed, 2), "tokens/sec")

    print(
        "Citation ID audit:",
        "PASS" if citation_audit["all_checks_pass"]
        else "REVIEW REQUIRED"
    )


if __name__ == "__main__":
    main()