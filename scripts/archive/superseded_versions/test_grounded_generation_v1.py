import json
import urllib.request
import urllib.error
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

KB_PATH = (
    ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "integrated"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

MODEL = "qwen3.5:4b"
OLLAMA_URL = "http://localhost:11434/api/chat"

OUTPUT_DIR = (
    ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "grounded_generation_v1"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD STATUTORY EVIDENCE
# ============================================================

def load_evidence():

    with open(KB_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    selected = []

    target_sections = {
        "CPA_2019_S082",
        "CPA_2019_S083",
        "CPA_2019_S084",
        "CPA_2019_S085",
        "CPA_2019_S086",
        "CPA_2019_S087",
    }

    for record in records:

        chunk_id = record.get("chunk_id", "")
        text = record.get("text", "")

        if not text.strip():
            continue

        # Select all chunks belonging to Sections 82–87.
        section_match = any(
            chunk_id == section
            or chunk_id.startswith(section + "_")
            for section in target_sections
        )

        # Select relevant Section 2 definition chunks.
        definition_match = (
            chunk_id.startswith("CPA_2019_S002")
            and any(
                term in text.lower()
                for term in [
                    "defect",
                    "product liability",
                    "product seller",
                    "product manufacturer",
                ]
            )
        )

        if section_match or definition_match:

            selected.append({
                "chunk_id": chunk_id,
                "source_document": record.get("source_document"),
                "chunk_type": record.get("chunk_type"),
                "text": text,
            })

    return selected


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

    prompt = f"""
You are a legal information assistant for an Indian consumer
protection website.

Answer the user's question using ONLY the statutory evidence
provided below.

STRICT RULES:

1. Do not use your pretrained legal knowledge to add facts.
2. Do not invent sections, rules, cases or legal requirements.
3. If the evidence does not establish something, explicitly
   say that the available evidence is insufficient.
4. Distinguish a defective-goods complaint from a product
   liability action.
5. Do not assume that every defective product automatically
   establishes product liability.
6. Do not recommend a civil court or another legal forum
   unless the evidence establishes that recommendation.
7. Cite the relevant section numbers.
8. Use simple language.
9. Do not reveal internal reasoning or thinking.
10. Return only the final answer.

QUESTION:

Explain the difference between a defective product complaint
and a product liability action under the Consumer Protection
Act, 2019. Give one simple example of each.

STATUTORY EVIDENCE:

{evidence_text}

FORMAT:

1. Defective product complaint
2. Product liability action
3. Main differences
4. Examples
5. Relevant statutory sections
6. Important limitation or uncertainty
"""

    return prompt


# ============================================================
# CALL OLLAMA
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

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=600
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

            return result

    except urllib.error.URLError as error:

        raise RuntimeError(
            f"Could not connect to Ollama: {error}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("GROUNDED GENERATION V1")
    print("=" * 65)

    print("\nLoading statutory knowledge base...")

    evidence = load_evidence()

    print(f"Selected evidence chunks: {len(evidence)}")

    if not evidence:
        raise RuntimeError(
            "No statutory evidence found. Check the KB paths and IDs."
        )

    print("\nSelected evidence:")

    for item in evidence:
        print(
            f"- {item['chunk_id']} | "
            f"{item['source_document']}"
        )

    print("\nGenerating grounded answer with Ollama...")
    print("This may take a little time.\n")

    prompt = build_prompt(evidence)

    result = generate_answer(prompt)

    message = result.get("message", {})

    answer = message.get("content", "").strip()

    if not answer:
        raise RuntimeError(
           "Ollama returned empty content. "
            f"Thinking field: {message.get('thinking', '')[:500]}"
        )

    if not answer:
        raise RuntimeError("Ollama returned an empty answer.")

    print("=" * 65)
    print("MODEL ANSWER")
    print("=" * 65)

    print(answer)

    output = {
        "version": "grounded_generation_v1",
        "model": MODEL,
        "evidence_count": len(evidence),
        "evidence": evidence,
        "question": (
            "Explain the difference between a defective product "
            "complaint and a product liability action under CPA 2019."
        ),
        "answer": answer,
        "evaluation_status": (
            "PRELIMINARY_NOT_HUMAN_VERIFIED"
        ),
        "generation_metrics": {
            "total_duration_ns": result.get("total_duration"),
            "prompt_eval_count": result.get("prompt_eval_count"),
            "eval_count": result.get("eval_count"),
            "eval_duration_ns": result.get("eval_duration"),
        }
    }

    output_path = (
        OUTPUT_DIR
        / "grounded_generation_result_v1.json"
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
    print(f"Output: {output_path}")

    if result.get("eval_count"):
        print(
            "Generated tokens:",
            result["eval_count"]
        )

    if result.get("eval_duration"):
        seconds = result["eval_duration"] / 1_000_000_000

        print(
            f"Generation speed: "
            f"{result['eval_count'] / seconds:.2f} tokens/sec"
        )


if __name__ == "__main__":
    main()