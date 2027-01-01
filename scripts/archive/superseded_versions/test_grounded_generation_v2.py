import json
import re
import urllib.request
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

KB_PATH = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "integrated"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_DIR = (
    ROOT / "data" / "knowledge_base" / "evaluation"
    / "grounded_generation_v2"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "qwen3.5:4b"
OLLAMA_URL = "http://localhost:11434/api/chat"


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

def load_kb():

    with open(KB_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    return records


# ============================================================
# SELECT STATUTORY EVIDENCE
# ============================================================

def select_evidence(records):

    evidence = []

    # Prefer complete parent sections over their split
    # embedding children.
    target_sections = {
        f"CPA_2019_S{i:03d}"
        for i in range(82, 88)
    }

    # Section 39 is stored as seven legal subsection chunks.
    target_sections.update(
        f"CPA_2019_S039_C{i:02d}"
        for i in range(1, 8)
    )

    selected_ids = set()

    for record in records:

        chunk_id = record.get("chunk_id", "")
        text = record.get("text", "")

        if not text.strip():
            continue

        # Complete statutory sections.
        if chunk_id in target_sections:

            selected_ids.add(chunk_id)

            evidence.append({
                "chunk_id": chunk_id,
                "source_document": record.get("source_document"),
                "chunk_type": record.get("chunk_type"),
                "text": text,
                "selection_reason": "TARGET_STATUTORY_SECTION"
            })

    # Select relevant Section 2 definitions.
    definition_terms = {
        "complainant": [
            "complainant"
        ],
        "complaint": [
            "complaint"
        ],
        "defect": [
            "defect"
        ],
        "harm": [
            "harm"
        ],
        "product liability": [
            "product liability"
        ]
    }

    for record in records:

        chunk_id = record.get("chunk_id", "")
        text = record.get("text", "")

        if not chunk_id.startswith("CPA_2019_S002"):
            continue

        if not text.strip():
            continue

        # Only Section 2 definition chunks.
        lower_text = text.lower()

        if not any(
            term in lower_text
            for terms in definition_terms.values()
            for term in terms
        ):
            continue

        # Avoid selecting both a complete parent and
        # its split children.
        parent_id = re.sub(
            r"__V2EMB\d+$",
            "",
            chunk_id
        )

        if parent_id in selected_ids:
            continue

        if chunk_id.endswith(tuple(
            f"__V2EMB{i:02d}" for i in range(1, 100)
        )):
            continue

        selected_ids.add(chunk_id)

        evidence.append({
            "chunk_id": chunk_id,
            "source_document": record.get("source_document"),
            "chunk_type": record.get("chunk_type"),
            "text": text,
            "selection_reason": "SECTION_2_DEFINITION"
        })

    # Sort for predictable evidence presentation.
    evidence.sort(key=lambda x: x["chunk_id"])

    return evidence


# ============================================================
# VALIDATE EVIDENCE
# ============================================================

def audit_evidence(evidence):

    print("\n" + "=" * 65)
    print("EVIDENCE SELECTION AUDIT")
    print("=" * 65)

    ids = [item["chunk_id"] for item in evidence]

    checks = {
        "Unique chunk IDs": len(ids) == len(set(ids)),

        "All 7 Section 39 chunks included": all(
            f"CPA_2019_S039_C{i:02d}" in ids
            for i in range(1, 8)
        ),

        "Sections 82-87 included": all(
            f"CPA_2019_S{i:03d}" in ids
            for i in range(82, 88)
        ),

        "No split embedding children": not any(
            "__V2EMB" in chunk_id
            for chunk_id in ids
        ),

        "All evidence has text": all(
            item["text"].strip()
            for item in evidence
        )
    }

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(f"\nTotal evidence chunks: {len(evidence)}")

    return all(checks.values())


# ============================================================
# BUILD PROMPT
# ============================================================

def build_prompt(evidence):

    evidence_text = ""

    for i, item in enumerate(evidence, start=1):

        evidence_text += (
            f"\n\n[EVIDENCE {i}]\n"
            f"Chunk ID: {item['chunk_id']}\n"
            f"Source: {item['source_document']}\n"
            f"Text:\n{item['text']}\n"
        )

    return f"""
You are a legal information assistant for an Indian
consumer protection website.

Answer using ONLY the statutory evidence supplied below.

STRICT REQUIREMENTS:

1. Do not rely on pretrained legal knowledge.
2. Never invent a section number or legal provision.
3. Cite the exact statutory section supporting each legal claim.
4. Distinguish a defective-goods complaint from a
   product liability action.
5. Do not assume that every defective product creates
   a product liability action.
6. Explain the meaning of harm using the supplied
   statutory definition.
7. Explain the role of the complainant where supported
   by the evidence.
8. Explain available remedies only using Section 39
   and other supplied statutory provisions.
9. Explain Section 87 carefully. Do not generalize
   its exceptions beyond what its text supports.
10. If the evidence does not establish a claim,
    explicitly state that it is uncertain.
11. Do not recommend a legal forum unless the evidence
    supports that recommendation.
12. Do not reveal internal reasoning.
13. Return only the final answer.

QUESTION:

Explain the difference between a defective product
complaint and a product liability action under the
Consumer Protection Act, 2019.

Give one example of each.

STATUTORY EVIDENCE:

{evidence_text}

ANSWER FORMAT:

1. Defective product complaint
2. Product liability action
3. Main differences
4. Examples
5. Relevant statutory sections
6. Limitations and exceptions
"""


# ============================================================
# OLLAMA GENERATION
# ============================================================

def generate_answer(prompt):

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
            "temperature": 0.1,
            "num_ctx": 8192
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urllib.request.urlopen(
        request,
        timeout=600
    ) as response:

        return json.loads(
            response.read().decode("utf-8")
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("GROUNDED GENERATION V2")
    print("=" * 65)

    print("\nLoading knowledge base...")

    records = load_kb()

    evidence = select_evidence(records)

    if not audit_evidence(evidence):
        raise RuntimeError(
            "Evidence selection audit failed. "
            "Inspect the missing statutory sections."
        )

    print("\nSELECTED EVIDENCE")

    for item in evidence:

        print(
            f"{item['chunk_id']} | "
            f"{item['selection_reason']}"
        )

    print("\nGenerating answer with Qwen 3.5 4B...")

    prompt = build_prompt(evidence)

    result = generate_answer(prompt)

    message = result.get("message", {})

    answer = message.get("content", "").strip()

    if not answer:

        raise RuntimeError(
            "Empty answer from Ollama. "
            f"Thinking: {message.get('thinking', '')[:500]}"
        )

    print("\n" + "=" * 65)
    print("MODEL ANSWER")
    print("=" * 65)

    print(answer)

    output = {
        "version": "grounded_generation_v2",
        "model": MODEL,
        "evidence_count": len(evidence),
        "evidence": evidence,
        "answer": answer,
        "evaluation_status": (
            "PRELIMINARY_NOT_HUMAN_VERIFIED"
        ),
        "generation_metrics": {
            "total_duration_ns": result.get("total_duration"),
            "prompt_eval_count": result.get("prompt_eval_count"),
            "eval_count": result.get("eval_count"),
            "eval_duration_ns": result.get("eval_duration")
        }
    }

    output_path = (
        OUTPUT_DIR
        / "grounded_generation_result_v2.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("GENERATION COMPLETE")
    print("=" * 65)

    print(f"Evidence chunks: {len(evidence)}")
    print(f"Generated tokens: {result.get('eval_count')}")

    if result.get("eval_duration"):

        seconds = (
            result["eval_duration"] / 1_000_000_000
        )

        speed = result["eval_count"] / seconds

        print(f"Generation speed: {speed:.2f} tokens/sec")

    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()