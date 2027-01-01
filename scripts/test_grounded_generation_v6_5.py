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

ROOT = Path(__file__).resolve().parents[1]

MODEL = "qwen3.5:4b"
OLLAMA_URL = "http://localhost:11434/api/chat"

TEMPERATURE = 0
NUM_CTX = 8192
NUM_PREDICT = 4500

RESULT_V642 = (
    ROOT
    / "data/knowledge_base/evaluation/"
    / "grounded_generation_v6_4_2/"
    / "grounded_generation_result_v6_4_2.json"
)

SPEC_FILE = (
    ROOT
    / "data/knowledge_base/evaluation/"
    / "grounded_generation_v6_5_spec/"
    / "grounded_generation_v6_5_correction_spec.json"
)

KB_FILE = (
    ROOT
    / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_DIR = (
    ROOT
    / "data/knowledge_base/evaluation/"
    / "grounded_generation_v6_5"
)

OUTPUT_FILE = OUTPUT_DIR / "grounded_generation_result_v6_5.json"
AUDIT_FILE = OUTPUT_DIR / "grounded_generation_v6_5_audit.json"


# ============================================================
# JSON HELPERS
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def walk_dicts(data):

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


def build_chunk_lookup(data):

    lookup = {}

    for record in walk_dicts(data):

        chunk_id = extract_chunk_id(record)

        if not chunk_id:
            continue

        text = extract_chunk_text(record)

        if text:
            lookup[chunk_id] = text

    return lookup


# ============================================================
# OLLAMA
# ============================================================

def call_ollama(system_prompt, user_prompt, stage_name):

    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "options": {
            "temperature": TEMPERATURE,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
        },
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    print(f"\nGenerating {stage_name}...")
    start = time.time()

    try:

        with urllib.request.urlopen(
            request,
            timeout=900,
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.URLError as e:

        raise RuntimeError(
            f"Ollama connection failed: {e}\n"
            "Check that Ollama is running."
        )

    elapsed = time.time() - start

    message = result.get("message", {})
    answer = message.get("content", "")

    if not answer.strip():

        raise RuntimeError(
            f"{stage_name} returned empty content.\n"
            f"Response keys: {list(result.keys())}\n"
            f"Thinking: {message.get('thinking', '')[:500]}"
        )

    tokens = result.get("eval_count", 0)

    speed = (
        tokens / elapsed
        if elapsed > 0 and tokens
        else None
    )

    print(f"{stage_name} completed.")
    print(f"Time: {elapsed:.2f} seconds")
    print(f"Output tokens: {tokens}")

    if speed:
        print(f"Speed: {speed:.2f} tokens/sec")

    return {
        "answer": answer.strip(),
        "elapsed_seconds": round(elapsed, 2),
        "output_tokens": tokens,
        "tokens_per_second": round(speed, 2) if speed else None,
        "model": MODEL,
    }


# ============================================================
# EVIDENCE FORMATTING
# ============================================================

def format_evidence(evidence_ids, chunk_lookup):

    blocks = []

    for chunk_id in evidence_ids:

        source_text = chunk_lookup.get(chunk_id)

        if not source_text:
            raise ValueError(
                f"Evidence source missing: {chunk_id}"
            )

        blocks.append(
            f"""
[EVIDENCE_ID: {chunk_id}]

{source_text}

[END_EVIDENCE]
"""
        )

    return "\n".join(blocks)


def format_corrections(issues, relevant_ids):

    blocks = []

    for issue in issues:

        issue_ids = set(issue.get("evidence_ids", []))

        # Include issues tied to this stage.
        if issue_ids and not issue_ids.intersection(relevant_ids):
            continue

        # Editorial issues without evidence IDs apply globally.
        if not issue_ids and issue.get("issue_id") != "V65-014":
            continue

        blocks.append(
            f"""
Issue: {issue.get('issue_id')}
Section: {issue.get('section')}
Severity: {issue.get('severity')}

Problem:
{issue.get('problem')}

Required correction:
{issue.get('required_correction')}

Recommended wording:
{issue.get('recommended_wording')}
"""
        )

    return "\n".join(blocks)


# ============================================================
# PROMPTS
# ============================================================

SYSTEM_PROMPT = """
You are a careful legal-information drafting assistant.

You must prepare a legally grounded explanation using ONLY
the supplied evidence chunks.

STRICT RULES:

1. Treat supplied statutory text as the controlling source.
2. Do not invent statutory provisions, qualifications,
   exceptions, definitions or legal tests.
3. Do not rely on outside legal knowledge.
4. Do not claim that a consumer will automatically win a case.
5. Distinguish statutory requirements from illustrative examples.
6. Preserve important statutory qualifications.
7. Do not expand a provision beyond its supplied wording.
8. Use plain, understandable English.
9. Cite statutory statements using the exact evidence IDs.
10. Citations must appear immediately after the sentence or
    paragraph they support.

CITATION FORMAT:

[CPA_2019_S002_D006_C01]

Only use evidence IDs supplied in the prompt.

Do not invent citation IDs.

Do not cite evidence that does not support the statement.

Do not use standalone citation-only paragraphs.

When explaining a provision, preserve its subsection structure.

If the supplied evidence does not establish a point, do not
guess or fill the gap.

Do not include a disclaimer that replaces the explanation.

The output should be a complete, carefully structured
consumer-facing legal information document.
"""


# ============================================================
# STAGE A
# ============================================================

def build_stage_a_prompt(evidence_text, corrections):

    return f"""
TASK: Prepare Part A of the Consumer Protection Act explanation.

COVER:

1. Section 2 definitions relevant to consumer complaints
   and product liability.
2. Section 82: Application of product liability chapter.
3. Section 83: Product liability action.
4. Section 84: Liability of product manufacturers.
5. Section 85: Liability of product service providers.
6. Section 86: Liability of product sellers.

Explain the relevant definitions and provisions in a logical
order.

For Section 2, cover the supplied definitions and distinguish
ordinary consumer complaints from product liability actions.

For Sections 82–86:

- Explain each statutory provision separately.
- Preserve all supplied statutory conditions.
- Explain the different liability grounds.
- Do not imply that every defective product automatically
  establishes a product liability action.
- Keep examples clearly labelled as illustrations.
- Do not promise a legal outcome.

IMPORTANT CORRECTIONS:

{corrections}

SUPPLIED LEGAL EVIDENCE:

{evidence_text}

OUTPUT REQUIREMENTS:

- Use clear headings.
- Use consistent numbering.
- Include all relevant supplied provisions.
- Do not add a Section 39 remedies explanation.
- Do not add Section 87 exceptions.
- Do not use placeholder text referring to another stage.
- Attach citations directly to the relevant statements.
- Do not introduce facts or law absent from the evidence.

Write Part A only.
"""


# ============================================================
# STAGE B
# ============================================================

def build_stage_b_prompt(evidence_text, corrections):

    return f"""
TASK: Prepare Part B of the Consumer Protection Act explanation.

COVER:

1. Section 39: Orders that may be passed by the District
   Commission under the supplied subsections.
2. Section 87: Exceptions to product liability actions.

SECTION 39 REQUIREMENTS:

- Explain each supplied clause separately.
- Preserve all qualifications and conditions.
- Cover clauses (a) through (n).
- Do not omit the qualification in clause (k) concerning
  a large number of consumers who are not conveniently
  identifiable.
- Distinguish compensation, punitive damages, corrective
  advertisements and other remedies.
- Do not invent procedural details absent from the evidence.

SECTION 87 REQUIREMENTS:

- Explain subsection (1).
- Before listing subsection (2)(a) through (d), explain
  the common introductory limitation concerning product
  liability actions based on failure to provide adequate
  warnings or instructions.
- Preserve the prescription-drug qualification in
  subsection (2)(d).
- Explain subsection (3) without expanding its scope.
- Do not rely solely on a user's professional knowledge
  to establish the statutory test concerning obvious
  or commonly known danger.

IMPORTANT CORRECTIONS:

{corrections}

SUPPLIED LEGAL EVIDENCE:

{evidence_text}

OUTPUT REQUIREMENTS:

- Use clear headings.
- Continue the overall explanation logically.
- Do not repeat the entire Section 2 definitions.
- Do not repeat Sections 82–86.
- Do not add placeholder text.
- Attach citations directly to the relevant statements.
- Use only the supplied evidence IDs.
- Do not introduce facts or law absent from the evidence.

Write Part B only.
"""


# ============================================================
# EVIDENCE GROUPING
# ============================================================

def split_evidence_ids(evidence_ids):

    stage_a = []
    stage_b = []
    unclassified = []

    for chunk_id in evidence_ids:

        if (
            chunk_id.startswith("CPA_2019_S002")
            or chunk_id.startswith("CPA_2019_S082")
            or chunk_id.startswith("CPA_2019_S083")
            or chunk_id.startswith("CPA_2019_S084")
            or chunk_id.startswith("CPA_2019_S085")
            or chunk_id.startswith("CPA_2019_S086")
        ):

            stage_a.append(chunk_id)

        elif (
            chunk_id.startswith("CPA_2019_S039")
            or chunk_id.startswith("CPA_2019_S087")
        ):

            stage_b.append(chunk_id)

        else:

            unclassified.append(chunk_id)

    return stage_a, stage_b, unclassified


# ============================================================
# CITATION AUDIT
# ============================================================

def extract_citations(text):

    return re.findall(
        r"\[([A-Z0-9_]+)\]",
        text
    )


def audit_citations(answer, supplied_ids):

    citations = extract_citations(answer)

    supplied = set(supplied_ids)
    cited = set(citations)

    invalid = sorted(cited - supplied)
    unused = sorted(supplied - cited)

    return {
        "citation_count": len(citations),
        "unique_citation_count": len(cited),
        "all_citations_valid": len(invalid) == 0,
        "invalid_citations": invalid,
        "unused_supplied_evidence_ids": unused,
        "all_supplied_evidence_cited": len(unused) == 0,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("GROUNDED GENERATION V6.5")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading V6.4.2 baseline...")
    baseline = load_json(RESULT_V642)

    print("Loading correction specification...")
    specification = load_json(SPEC_FILE)

    print("Loading integrated knowledge base...")
    kb_data = load_json(KB_FILE)

    chunk_lookup = build_chunk_lookup(kb_data)

    evidence_ids = specification.get(
        "original_evidence_ids",
        []
    )

    if not evidence_ids:
        raise ValueError(
            "No original evidence IDs found in correction specification."
        )

    evidence_ids = sorted(set(evidence_ids))

    stage_a_ids, stage_b_ids, unclassified = (
        split_evidence_ids(evidence_ids)
    )

    # --------------------------------------------------------
    # PRE-GENERATION CHECKS
    # --------------------------------------------------------

    print("\nPRE-GENERATION EVIDENCE AUDIT")
    print("-" * 70)

    print("Total evidence IDs:", len(evidence_ids))
    print("Stage A evidence IDs:", len(stage_a_ids))
    print("Stage B evidence IDs:", len(stage_b_ids))
    print("Unclassified evidence IDs:", len(unclassified))

    missing_ids = [
        chunk_id
        for chunk_id in evidence_ids
        if chunk_id not in chunk_lookup
    ]

    print("Missing source chunks:", len(missing_ids))

    if missing_ids:
        raise ValueError(
            f"Missing evidence chunks: {missing_ids}"
        )

    if unclassified:
        raise ValueError(
            f"Unclassified evidence IDs: {unclassified}"
        )

    if len(evidence_ids) != 28:
        raise ValueError(
            f"Expected 28 evidence IDs, found {len(evidence_ids)}"
        )

    if len(stage_a_ids) != 19:
        raise ValueError(
            f"Expected 19 Stage A chunks, found {len(stage_a_ids)}"
        )

    if len(stage_b_ids) != 9:
        raise ValueError(
            f"Expected 9 Stage B chunks, found {len(stage_b_ids)}"
        )

    print("Evidence grouping: PASS")

    # --------------------------------------------------------
    # CORRECTION SPECIFICATION
    # --------------------------------------------------------

    issues = specification.get(
        "correction_issues",
        []
    )

    if len(issues) != 15:
        raise ValueError(
            f"Expected 15 correction issues, found {len(issues)}"
        )

    # --------------------------------------------------------
    # STAGE A
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE A — DEFINITIONS AND PRODUCT LIABILITY")
    print("=" * 70)

    stage_a_evidence = format_evidence(
        stage_a_ids,
        chunk_lookup
    )

    stage_a_corrections = format_corrections(
        issues,
        set(stage_a_ids)
    )

    stage_a_prompt = build_stage_a_prompt(
        stage_a_evidence,
        stage_a_corrections
    )

    stage_a_result = call_ollama(
        SYSTEM_PROMPT,
        stage_a_prompt,
        "STAGE A"
    )

    # Save Stage A immediately.
    with open(
        OUTPUT_DIR / "stage_a_result.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            stage_a_result,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # STAGE B
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE B — REMEDIES AND EXCEPTIONS")
    print("=" * 70)

    stage_b_evidence = format_evidence(
        stage_b_ids,
        chunk_lookup
    )

    stage_b_corrections = format_corrections(
        issues,
        set(stage_b_ids)
    )

    stage_b_prompt = build_stage_b_prompt(
        stage_b_evidence,
        stage_b_corrections
    )

    stage_b_result = call_ollama(
        SYSTEM_PROMPT,
        stage_b_prompt,
        "STAGE B"
    )

    with open(
        OUTPUT_DIR / "stage_b_result.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            stage_b_result,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # COMBINE ANSWERS
    # --------------------------------------------------------

    combined_answer = (
        stage_a_result["answer"]
        + "\n\n"
        + stage_b_result["answer"]
    )

    citation_audit = audit_citations(
        combined_answer,
        evidence_ids
    )

    # --------------------------------------------------------
    # GENERATION RESULT
    # --------------------------------------------------------

    result = {
        "version": "V6.5",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "model": MODEL,
        "generation_method": "TWO_STAGE_GROUNDED_GENERATION",
        "base_version": "V6.4.2",
        "base_version_modified": False,
        "correction_specification": str(SPEC_FILE),
        "evidence_count": len(evidence_ids),
        "stage_a_evidence_count": len(stage_a_ids),
        "stage_b_evidence_count": len(stage_b_ids),
        "evidence_ids": evidence_ids,
        "stage_a": stage_a_result,
        "stage_b": stage_b_result,
        "combined_answer": combined_answer,
        "citation_audit": citation_audit,
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # FINAL GENERATION AUDIT
    # --------------------------------------------------------

    audit = {
        "version": "V6.5",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "evidence_integrity": {
            "expected_evidence_count": 28,
            "actual_evidence_count": len(evidence_ids),
            "missing_source_chunks": missing_ids,
            "stage_a_count": len(stage_a_ids),
            "stage_b_count": len(stage_b_ids),
            "unclassified_ids": unclassified,
            "all_evidence_sources_found": len(missing_ids) == 0,
            "evidence_grouping_valid": (
                len(stage_a_ids) == 19
                and len(stage_b_ids) == 9
                and len(unclassified) == 0
            ),
        },
        "generation": {
            "stage_a_completed": bool(
                stage_a_result["answer"]
            ),
            "stage_b_completed": bool(
                stage_b_result["answer"]
            ),
            "stage_a_tokens": stage_a_result["output_tokens"],
            "stage_b_tokens": stage_b_result["output_tokens"],
            "stage_a_time_seconds": stage_a_result["elapsed_seconds"],
            "stage_b_time_seconds": stage_b_result["elapsed_seconds"],
        },
        "citation_audit": citation_audit,
        "limitations": [
            "Citation validity does not establish legal accuracy.",
            "Unused evidence IDs require review.",
            "The answer requires independent legal-content review.",
            "This audit does not establish retrieval relevance.",
        ],
        "result": (
            "GENERATION_COMPLETED_PENDING_CONTENT_AUDIT"
        ),
    }

    with open(
        AUDIT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("V6.5 GENERATION REPORT")
    print("=" * 70)

    print("Stage A completed:", bool(stage_a_result["answer"]))
    print("Stage B completed:", bool(stage_b_result["answer"]))

    print(
        "Total generated tokens:",
        stage_a_result["output_tokens"]
        + stage_b_result["output_tokens"]
    )

    print(
        "Total citations:",
        citation_audit["citation_count"]
    )

    print(
        "Unique citations:",
        citation_audit["unique_citation_count"]
    )

    print(
        "All citation IDs valid:",
        citation_audit["all_citations_valid"]
    )

    print(
        "Invalid citations:",
        citation_audit["invalid_citations"]
    )

    print(
        "Supplied evidence not cited:",
        len(citation_audit["unused_supplied_evidence_ids"])
    )

    print("\nSAVED FILES")
    print("-" * 70)

    print(OUTPUT_FILE)
    print(AUDIT_FILE)

    print(OUTPUT_DIR / "stage_a_result.json")
    print(OUTPUT_DIR / "stage_b_result.json")

    print("\n" + "=" * 70)
    print("GENERATION COMPLETED.")
    print("Independent legal-content audit is still required.")
    print("=" * 70)


if __name__ == "__main__":
    main()