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
    / "data/knowledge_base/evaluation/grounded_generation_v4"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "grounded_generation_result_v4.json"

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
# REQUIRED EVIDENCE IDS
# ============================================================

REQUIRED_IDS = {
    # --------------------------------------------------------
    # SECTION 2 DEFINITIONS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # SECTION 39: ALL SEVEN CHUNKS
    # --------------------------------------------------------

    *{
        f"CPA_2019_S039_C{i:02d}"
        for i in range(1, 8)
    },

    # --------------------------------------------------------
    # SECTIONS 82-85: COMPLETE PARENT RECORDS
    # --------------------------------------------------------

    "CPA_2019_S082",
    "CPA_2019_S083",
    "CPA_2019_S084",
    "CPA_2019_S085",

    # --------------------------------------------------------
    # SECTION 86: SPLIT CHILDREN
    # --------------------------------------------------------

    "CPA_2019_S086__V2EMB01",
    "CPA_2019_S086__V2EMB02",

    # --------------------------------------------------------
    # SECTION 87: SPLIT CHILDREN
    # --------------------------------------------------------

    "CPA_2019_S087__V2EMB01",
    "CPA_2019_S087__V2EMB02",
}


# ============================================================
# EXACT CITATION MAP
# ============================================================

CITATION_MAP = {
    "Section 2 definitions": [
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
    ],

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

def load_evidence():

    print("Loading knowledge base...")

    with open(
        KB_PATH,
        "r",
        encoding="utf-8"
    ) as f:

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
# EVIDENCE SELECTION AUDIT
# ============================================================

def audit_evidence(evidence):

    print("\n" + "=" * 65)
    print("EVIDENCE SELECTION AUDIT")
    print("=" * 65)

    ids = [
        record["chunk_id"]
        for record in evidence
    ]

    checks = {

        "Unique chunk IDs": (
            len(ids) == len(set(ids))
        ),

        "All Section 2 definition chunks included": (
            all(
                chunk_id in ids
                for chunk_id in CITATION_MAP[
                    "Section 2 definitions"
                ]
            )
        ),

        "All 7 Section 39 chunks included": (
            all(
                f"CPA_2019_S039_C{i:02d}" in ids
                for i in range(1, 8)
            )
        ),

        "Sections 82-85 included": (
            all(
                f"CPA_2019_S{i:03d}" in ids
                for i in range(82, 86)
            )
        ),

        "Section 86 split children included": (
            all(
                f"CPA_2019_S086__V2EMB{i:02d}" in ids
                for i in range(1, 3)
            )
        ),

        "Section 87 split children included": (
            all(
                f"CPA_2019_S087__V2EMB{i:02d}" in ids
                for i in range(1, 3)
            )
        ),

        "No duplicate Section 86/87 parent records": (
            "CPA_2019_S086" not in ids
            and "CPA_2019_S087" not in ids
        ),

        "All evidence has text": (
            all(
                bool(record.get("text", "").strip())
                for record in evidence
            )
        ),

    }

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        f"\nTotal evidence chunks: {len(evidence)}"
    )

    if not all(checks.values()):

        raise RuntimeError(
            "Evidence selection audit failed."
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
# BUILD EVIDENCE CONTEXT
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
# BUILD EXACT CITATION MAP TEXT
# ============================================================

def build_citation_map():

    lines = []

    for topic, ids in CITATION_MAP.items():

        lines.append(f"\n{topic}:")

        for chunk_id in ids:

            lines.append(f"[{chunk_id}]")

    return "\n".join(lines)


# ============================================================
# GENERATION PROMPT
# ============================================================

def build_prompt(context):

    citation_map = build_citation_map()

    return f"""
You are a careful Indian consumer-law information assistant.

Your task is to explain the difference between an ordinary
defective-goods complaint and a product liability action under
the Consumer Protection Act, 2019.

Use ONLY the statutory evidence supplied below.

Do not use external knowledge or remembered legal provisions.


============================================================
1. SOURCE RESTRICTION
============================================================

All legal claims must be supported by the supplied statutory text.

Do not invent:

- Legal provisions.
- Definitions.
- Subsection numbers.
- Liability conditions.
- Exceptions.
- Remedies.
- Court procedures.

If the evidence does not establish a point, explicitly state:

"The supplied statutory evidence does not establish this point."


============================================================
2. EXACT STATUTORY REFERENCES
============================================================

Never confuse a definition clause with a standalone section.

For example:

Section 2(34) is a definition inside Section 2.

Section 2(35) is another definition inside Section 2.

Section 34 and Section 35 are separate statutory provisions.

These references are NOT interchangeable.

When referring to a definition, write:

"Section 2(34)"

NOT:

"Section 34"

When referring to a definition, write:

"Section 2(35)"

NOT:

"Section 35"

Never convert a subsection or definition number into
a standalone section number.


============================================================
3. EXACT EVIDENCE CITATIONS
============================================================

Every important legal statement must include an evidence ID.

Use this exact format:

[CPA_2019_S084]

Only use evidence IDs that actually appear in the supplied
evidence and citation map.

Never invent subsection-level chunk IDs.

Never shorten or modify an evidence ID.

The citation must immediately follow the statement it supports.


EXACT CITATION MAP:

{citation_map}


============================================================
4. SECTION 39 REMEDIES
============================================================

Use the correct Section 39 chunk for each remedy.

Section 39(1)(a)-(c):
Use CPA_2019_S039_C01.

Section 39(1)(d)-(f):
Use CPA_2019_S039_C02.

Section 39(1)(g)-(j):
Use CPA_2019_S039_C03.

Section 39(1)(k) onward:
Use CPA_2019_S039_C04.

Do not cite C01 for every remedy.

Explain remedies only to the extent supported by the text.

Do not imply that every remedy is automatically available
in every consumer dispute.

Distinguish between the different statutory orders.


============================================================
5. PRODUCT LIABILITY
============================================================

Explain separately:

- Product liability.
- Product liability action.
- Manufacturer liability.
- Product service provider liability.
- Product seller liability.

Distinguish the definitions in Section 2 from the
substantive provisions in Chapter VI.

Do not state that every product defect automatically
establishes a product liability action.

Explain the significance of "harm" under Section 2(22).

Do not describe ordinary economic loss as automatically
recoverable under the product liability framework.


============================================================
6. SECTION 86: PRODUCT SELLER LIABILITY
============================================================

Section 86 applies to a product seller who is not a
product manufacturer.

Explain the statutory conditions using the complete
supplied Section 86 evidence.

Do not oversimplify seller liability.

Do not imply that every retailer automatically becomes
liable merely because a product is defective.

Preserve the distinctions between the different
conditions listed in Section 86.


============================================================
7. SECTION 87: EXCEPTIONS
============================================================

Section 87(1):

Concerns a product seller where, at the time of harm,
the product was misused, altered or modified.

Section 87(2):

Provides specified exceptions for product manufacturers
in product liability actions based on failure to provide
adequate warnings or instructions.

Section 87(3):

Addresses manufacturer liability for failure to instruct
or warn about dangers that are obvious or commonly known.

Do not describe all these provisions as general exemptions
applicable to every manufacturer and seller.

Preserve the exact scope of each subsection.

Do not merge the seller exception with the manufacturer
exceptions.


============================================================
8. MANUFACTURER LIABILITY
============================================================

Explain Section 84 using the exact statutory conditions.

Distinguish the different grounds listed in subsection (1).

Do not state that all grounds must exist together.

Explain subsection (2) separately.


============================================================
9. SERVICE PROVIDER LIABILITY
============================================================

Explain Section 85 using the supplied statutory text.

Do not replace the statutory conditions with a simplified
general statement.

Preserve the distinction between service deficiency,
negligence, failure to warn and express warranty.


============================================================
10. RESPONSE STRUCTURE
============================================================

Use the following structure:

1. Ordinary defective-goods complaint.
2. Product liability action.
3. Meaning of defect and harm.
4. Main legal differences.
5. Manufacturer liability.
6. Product service provider liability.
7. Product seller liability.
8. Remedies under Section 39.
9. Exceptions under Section 87.
10. Practical examples.
11. Relevant statutory references.
12. Important limitations.

Use a comparison table.

Use clear language suitable for ordinary Indian consumers.

Do not guarantee legal success.

Do not pretend to be a lawyer.


============================================================
STATUTORY EVIDENCE
============================================================

{context}


============================================================
FINAL SELF-CHECK
============================================================

Before producing the answer, verify:

1. Every definition reference uses the correct Section 2 number.
2. No unsupported standalone section reference is introduced.
3. Every citation ID exists in the supplied citation map.
4. Section 39 remedies use the correct evidence chunk.
5. Section 86 conditions are not oversimplified.
6. Section 87 exceptions are correctly scoped.
7. No legal claim is presented as established without evidence.

If something cannot be verified, state the limitation.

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
        record["chunk_id"]
        for record in evidence
    }

    allowed_ids = {
        chunk_id
        for ids in CITATION_MAP.values()
        for chunk_id in ids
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

        "All cited IDs supplied": (
            len(invalid_ids) == 0
        ),

        "All citations belong to citation map": (
            cited_ids.issubset(allowed_ids)
        ),

    }

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        f"\nUnique citations found: {len(cited_ids)}"
    )

    print(
        f"Valid citations: {len(valid_ids)}"
    )

    if invalid_ids:

        print("\nINVALID CITATIONS:")

        for item in sorted(invalid_ids):

            print(item)

    if valid_ids:

        print("\nVALID CITATIONS:")

        for item in sorted(valid_ids):

            print(item)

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
        "\nNOTE: This audit verifies citation ID existence "
        "and membership in the approved citation map. "
        "It does not establish whether the cited chunk "
        "actually supports the associated legal statement."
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

        "version": "grounded_generation_v4",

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
            record["chunk_id"]
            for record in evidence
        ],

        "evidence_audit": evidence_audit,

        "citation_map": CITATION_MAP,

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
    print("GROUNDED GENERATION V4")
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

    print(
        "Evidence chunks:",
        len(evidence)
    )

    print(
        "Generated tokens:",
        tokens
    )

    print(
        "Generation speed:",
        round(speed, 2),
        "tokens/sec"
    )

    print(
        "Citation ID audit:",
        "PASS"
        if citation_audit["all_checks_pass"]
        else "REVIEW REQUIRED"
    )


if __name__ == "__main__":
    main()
