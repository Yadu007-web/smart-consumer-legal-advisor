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

PREVIOUS_RESULT = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_4" /
    "grounded_generation_result_v6_4.json"
)

OUTPUT_DIR = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_4_1"
)

OUTPUT_PATH = OUTPUT_DIR / "grounded_generation_result_v6_4_1.json"

OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL = "qwen3.5:4b"


# ============================================================
# REQUIRED EVIDENCE
# ============================================================

REQUIRED_IDS = [
    "CPA_2019_S082",
    "CPA_2019_S083",
    "CPA_2019_S084",
    "CPA_2019_S086__V2EMB01",
    "CPA_2019_S087__V2EMB01",
    "CPA_2019_S087__V2EMB02",
]


# ============================================================
# LOAD DATA
# ============================================================

def get_chunk_id(record):

    metadata = record.get("metadata", {})

    return (
        record.get("chunk_id")
        or record.get("id")
        or metadata.get("chunk_id")
    )


def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_sources():

    print("Loading previous V6.4 result...")

    if not PREVIOUS_RESULT.exists():
        raise FileNotFoundError(
            f"Previous result not found: {PREVIOUS_RESULT}"
        )

    previous = load_json(PREVIOUS_RESULT)

    print("Loading integrated knowledge base...")

    records = load_json(KB_PATH)

    lookup = {
        get_chunk_id(record): record
        for record in records
        if get_chunk_id(record)
    }

    missing = [
        chunk_id
        for chunk_id in REQUIRED_IDS
        if chunk_id not in lookup
    ]

    if missing:
        raise ValueError(
            "Missing required evidence:\n"
            + "\n".join(missing)
        )

    evidence = [
        lookup[chunk_id]
        for chunk_id in REQUIRED_IDS
    ]

    return previous, evidence


# ============================================================
# EVIDENCE CONTEXT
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
# SUPPLEMENTARY GENERATION PROMPT
# ============================================================

def build_prompt(context):

    return f"""
You are an Indian consumer-law information assistant.

Use ONLY the statutory evidence supplied below.

Generate a supplementary section for an existing explanation
of the Consumer Protection Act, 2019.

Do not repeat Sections 2, 39, 84, 85, 86 or 87 generally.

Your task has two parts.


============================================================
PART 1 — SECTIONS 82 AND 83
============================================================

Explain Section 82 accurately.

Explain the scope and application of the product liability
chapter, preserving the statutory wording and conditions.

Citation:
[CPA_2019_S082]

Explain Section 83 accurately.

Explain against whom a product liability action may be brought
under the provision.

Distinguish the relevant categories:
- Product manufacturer.
- Product service provider.
- Product seller.

Do not expand the provision beyond the supplied statutory text.

Citation:
[CPA_2019_S083]


============================================================
PART 2 — CORRECTED PRACTICAL EXAMPLES
============================================================

Provide exactly three separate illustrations.


ILLUSTRATION A — SECTION 86(b)

A product seller alters or modifies a product.

The alteration or modification must be a substantial factor
in causing the harm.

The example must involve an alteration by the SELLER,
not by the consumer.

Cite:
[CPA_2019_S086__V2EMB01]


ILLUSTRATION B — SECTION 87(1)

Explain the statutory situation in which a product liability
action cannot be brought against a product seller when,
at the time of harm, the product was misused, altered
or modified.

Do not confuse this with Section 86(b).

Do not say that ignoring a warning label automatically
establishes misuse.

Cite:
[CPA_2019_S087__V2EMB01]


ILLUSTRATION C — SECTION 87(3)

Give a separate example involving a danger that is obvious
or commonly known, or ought to have been known considering
the product's characteristics.

Keep the example specifically connected to failure to
instruct or warn.

Do not confuse this provision with Section 87(1).

Cite:
[CPA_2019_S087__V2EMB02]


============================================================
STRICT RULES
============================================================

1. Use only supplied evidence.
2. Do not invent statutory provisions.
3. Do not guarantee a legal outcome.
4. Label examples as illustrations.
5. Put citations on the same paragraph as the explanation.
6. Do not introduce new legal exceptions.
7. Do not say that Section 87(2) applies to every type
   of product liability claim.


============================================================
RESPONSE FORMAT
============================================================

### 1. Scope of Product Liability Chapter — Section 82

### 2. Persons Against Whom Action May Be Brought — Section 83

### 3. Corrected Practical Examples

Include three numbered illustrations:
- Section 86(b)
- Section 87(1)
- Section 87(3)


============================================================
SUPPLIED STATUTORY EVIDENCE
============================================================

{context}
"""


# ============================================================
# OLLAMA GENERATION
# ============================================================

def generate_supplement(prompt):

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
            "num_predict": 1800,
        },
    }

    print("\nGenerating supplementary section...")

    start = time.time()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=600,
    )

    response.raise_for_status()

    result = response.json()

    elapsed = time.time() - start

    answer = result.get("message", {}).get("content", "")

    if not answer.strip():
        raise ValueError("Supplementary generation returned empty text.")

    return {

        "answer": answer,

        "generated_tokens": result.get("eval_count", 0),

        "elapsed_seconds": round(elapsed, 2),

        "done_reason": result.get("done_reason"),

        "prompt_eval_count": result.get("prompt_eval_count"),

        "eval_count": result.get("eval_count"),
    }


# ============================================================
# REMOVE OLD PRACTICAL EXAMPLE SECTIONS
# ============================================================

def remove_heading_section(text, heading_pattern):

    lines = text.splitlines()

    output = []
    removing = False

    for line in lines:

        if re.match(
            heading_pattern,
            line.strip(),
            re.IGNORECASE
        ):
            removing = True
            continue

        if removing:

            # Stop when the next Markdown heading appears.
            if re.match(r"^#{1,6}\s+", line.strip()):
                removing = False
                output.append(line)

            continue

        output.append(line)

    return "\n".join(output).strip()


def clean_stage_a(answer):

    # Remove old practical examples but retain Section 86.
    return remove_heading_section(
        answer,
        r"^#{1,6}\s*7\.\s*Practical Examples"
    )


def clean_stage_b(answer):

    # Remove the old Section 87 practical examples.
    return remove_heading_section(
        answer,
        r"^#{1,6}\s*4\.\s*Practical Examples"
    )


# ============================================================
# BUILD FINAL ANSWER
# ============================================================

def build_combined_answer(stage_a, stage_b, supplement):

    cleaned_a = clean_stage_a(stage_a)
    cleaned_b = clean_stage_b(stage_b)

    return (
        cleaned_a
        + "\n\n"
        + supplement
        + "\n\n"
        + cleaned_b
    )


# ============================================================
# CITATION UTILITIES
# ============================================================

def extract_citations(text):

    return re.findall(
        r"\[([A-Z0-9_]+)\]",
        text
    )


def section_block(text, label):

    """
    Find the text beginning at a section label and ending
    at the next section label or Markdown heading.

    This supports labels formatted as:
    - Section 39(1)(a)
    - **Section 39(1)(a)**
    - Section 86(a)
    """

    lines = text.splitlines()

    start = None

    label_pattern = re.compile(
        r"^\s*(?:[-*]\s*)?\**\s*"
        + re.escape(label)
        + r"\s*\**\s*:?\s*$",
        re.IGNORECASE
    )

    for i, line in enumerate(lines):

        if label_pattern.match(line):
            start = i
            break

        # Also accept a label followed by text on the same line.
        if re.search(
            r"\b" + re.escape(label) + r"\b",
            line,
            re.IGNORECASE
        ):
            start = i
            break

    if start is None:
        return ""

    block = []

    for i in range(start, len(lines)):

        if i > start:

            current = lines[i].strip()

            if re.match(r"^#{1,6}\s+", current):
                break

            if re.match(
                r"^\s*(?:[-*]\s*)?\**\s*"
                r"(?:Section\s+\d+)",
                current,
                re.IGNORECASE
            ):
                break

        block.append(lines[i])

    return "\n".join(block)


# ============================================================
# ROBUST SUBSECTION AUDIT
# ============================================================

EXPECTED_SUBSECTIONS = {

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


def audit_subsections(answer):

    results = {}

    for label, expected_id in EXPECTED_SUBSECTIONS.items():

        block = section_block(answer, label)

        citations = extract_citations(block)

        passed = expected_id in citations

        results[label] = {

            "status": "PASS" if passed else "FAIL",

            "expected_citation": expected_id,

            "found_citations": citations,

            "section_text_found": bool(block),
        }

    return results


# ============================================================
# FULL AUDIT
# ============================================================

def run_audit(answer, supplement, evidence):

    evidence_ids = {
        get_chunk_id(record)
        for record in evidence
    }

    citations = set(
        extract_citations(answer)
    )

    invalid = sorted(
        citations - evidence_ids
    )

    checks = {

        "All citations refer to supplied evidence":
            len(invalid) == 0,

        "Section 82 explanation and citation":
            "CPA_2019_S082" in extract_citations(supplement),

        "Section 83 explanation and citation":
            "CPA_2019_S083" in extract_citations(supplement),

        "Section 86(b) corrected example citation":
            "CPA_2019_S086__V2EMB01" in extract_citations(supplement),

        "Section 87(1) example citation":
            "CPA_2019_S087__V2EMB01" in extract_citations(supplement),

        "Section 87(3) example citation":
            "CPA_2019_S087__V2EMB02" in extract_citations(supplement),

        "Old Stage A examples removed":
            "Illustration 1: Ordinary Defective-Goods Complaint" not in answer,

        "Old Stage B examples removed":
            "Illustration 1: Service provider liability under Section 85" not in answer,

        "Section 87(2)(d) drug qualification preserved":
            "not been prescribed by a medical practitioner"
            in answer.lower(),

        "Section 39 restrictive trade practice preserved":
            bool(re.search(
                r"Section\s+39\s*\(\s*1\s*\)\s*\(\s*g\s*\)"
                r".{0,500}restrictive trade practice",
                answer,
                re.IGNORECASE | re.DOTALL
            )),

        "Section 39 minimum 25 percent preserved":
            "twenty-five per cent" in answer.lower()
            or "25 per cent" in answer.lower()
            or "25%" in answer,

        "Section 85 conscious withholding preserved":
            "conscious withholding" in answer.lower(),

        "Section 86(d) enforcement condition preserved":
            bool(re.search(
                r"Section\s+86\s*\(\s*d\s*\)"
                r".{0,600}enforced",
                answer,
                re.IGNORECASE | re.DOTALL
            )),

        "Section 87 warning-label caution preserved":
            "ignoring a warning label automatically" not in answer.lower(),
    }

    subsection_results = audit_subsections(answer)

    for label, result in subsection_results.items():

        checks[f"{label} citation"] = (
            result["status"] == "PASS"
        )

    passed = sum(checks.values())

    print("\n" + "=" * 70)
    print("V6.4.1 INDEPENDENT STRUCTURAL AUDIT")
    print("=" * 70)

    for name, result in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if result else 'FAIL'}"
        )

    print("\nSubsection citation audit:")

    for label, result in subsection_results.items():

        print(
            f"{label}: {result['status']} "
            f"{result['found_citations']}"
        )

    print("\nInvalid citations:", invalid)

    return {

        "checks": checks,

        "passed": passed,

        "total": len(checks),

        "subsection_results": subsection_results,

        "invalid_citations": invalid,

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
    previous,
    evidence,
    supplement_result,
    combined_answer,
    audit,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {

        "version": "grounded_generation_v6_4_1",

        "model": MODEL,

        "generation_method": "preserved_two_stage_plus_supplement",

        "previous_version": "grounded_generation_v6_4",

        "stage_a": previous["stage_a"],

        "stage_b": previous["stage_b"],

        "supplementary_generation": supplement_result,

        "combined_answer": combined_answer,

        "evidence_ids": [
            get_chunk_id(record)
            for record in evidence
        ],

        "audit": audit,

        "limitations": [

            "Automated citation checks establish citation presence, "
            "not legal correctness.",

            "The supplementary answer requires source-level review.",

            "The original Stage A and Stage B generations are preserved "
            "without regeneration.",

            "This remains an experimental local LLM evaluation.",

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

    print("\nSaved:", OUTPUT_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    previous, evidence = load_sources()

    print("\nRequired evidence loaded:", len(evidence))

    context = build_context(evidence)

    prompt = build_prompt(context)

    supplement_result = generate_supplement(prompt)

    supplement = supplement_result["answer"]

    print("\n" + "=" * 70)
    print("SUPPLEMENTARY GENERATION")
    print("=" * 70)

    print(supplement)

    stage_a = previous["stage_a"]["answer"]
    stage_b = previous["stage_b"]["answer"]

    combined_answer = build_combined_answer(
        stage_a,
        stage_b,
        supplement
    )

    audit = run_audit(
        combined_answer,
        supplement,
        evidence
    )

    save_result(
        previous,
        evidence,
        supplement_result,
        combined_answer,
        audit
    )

    print("\n" + "=" * 70)
    print("V6.4.1 COMPLETE")
    print("=" * 70)

    print("Supplement tokens:", supplement_result["generated_tokens"])

    print(
        "Audit:",
        audit["passed"],
        "/",
        audit["total"]
    )

    print("Verdict:", audit["verdict"])


if __name__ == "__main__":
    main()