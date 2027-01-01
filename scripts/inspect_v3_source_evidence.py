import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULT_FILE = (
    ROOT / "data/knowledge_base/evaluation/"
    / "retrieval_to_generation_v3/retrieval_to_generation_result_v3.json"
)
KB_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)
OUTPUT_FILE = (
    ROOT / "data/knowledge_base/evaluation/"
    / "retrieval_to_generation_v3/v3_source_evidence_inspection.txt"
)

def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def records_from_kb(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("records", "chunks", "data", "knowledge_base"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        # Some KB files are dictionaries keyed by chunk ID.
        if all(isinstance(v, dict) for v in data.values()):
            records = []
            for key, value in data.items():
                item = dict(value)
                item.setdefault("chunk_id", key)
                records.append(item)
            return records
    raise ValueError("Could not identify the KB record list structure.")

def main():
    if not RESULT_FILE.exists():
        raise FileNotFoundError(f"V3 result not found: {RESULT_FILE}")
    if not KB_FILE.exists():
        raise FileNotFoundError(f"Knowledge base not found: {KB_FILE}")

    result = load_json(RESULT_FILE)
    kb_data = load_json(KB_FILE)
    kb_records = records_from_kb(kb_data)

    kb_lookup = {}
    for record in kb_records:
        if isinstance(record, dict) and record.get("chunk_id"):
            kb_lookup[record["chunk_id"]] = record

    selection = result.get("evidence_selection", {})
    selected = selection.get("evidence", [])
    answer = result.get("answer", result.get("generation", {}).get("answer", ""))

    if not selected:
        raise ValueError(
            "No evidence_selection.evidence records found in the V3 result."
        )

    lines = []
    lines.append("=" * 88)
    lines.append("V3 SOURCE EVIDENCE INSPECTION")
    lines.append("=" * 88)
    lines.append(f"Selected evidence records: {len(selected)}")
    lines.append(f"KB records indexed: {len(kb_lookup)}")
    lines.append("")

    for item in selected:
        chunk_id = item.get("chunk_id", "")
        source = kb_lookup.get(chunk_id)
        lines.append("-" * 88)
        lines.append(f"SELECTED ID: {chunk_id}")
        lines.append(f"LEGAL ISSUE: {item.get('legal_issue')}")
        lines.append(f"SELECTION REASON: {item.get('selection_reason')}")
        lines.append(f"CROSS-ENCODER SCORE: {item.get('cross_encoder_score')}")
        lines.append(f"KB LOOKUP: {'FOUND' if source else 'NOT FOUND'}")

        if source:
            for field in (
                "source_document", "source_version", "source_pages",
                "chunk_type", "section", "rule", "title"
            ):
                if source.get(field) is not None:
                    lines.append(f"{field.upper()}: {source.get(field)}")
            text = source.get("text", "")
        else:
            # Fall back to the exact text embedded in the V3 evidence object.
            text = item.get("text", "")
            lines.append("Using text embedded in V3 result.")

        lines.append("SOURCE TEXT:")
        lines.append(text or "[EMPTY SOURCE TEXT]")
        lines.append("")

    lines.append("=" * 88)
    lines.append("GENERATED ANSWER")
    lines.append("=" * 88)
    lines.append(answer or "[ANSWER NOT FOUND]")
    lines.append("")

    lines.append("=" * 88)
    lines.append("CITATION-TO-EVIDENCE INDEX")
    lines.append("=" * 88)
    cited_ids = sorted(set(re.findall(r"\[([A-Za-z0-9_]+)\]", answer or "")))
    selected_ids = {item.get("chunk_id") for item in selected}
    for citation in cited_ids:
        lines.append(
            f"{citation} | {'SELECTED' if citation in selected_ids else 'NOT IN SELECTED EVIDENCE'}"
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print("=" * 88)
    print("V3 SOURCE EVIDENCE INSPECTION COMPLETE")
    print("=" * 88)
    print("Selected evidence:", len(selected))
    print("Citations in answer:", len(cited_ids))
    print("Saved inspection:", OUTPUT_FILE)
    print("\nPlease paste the contents of this inspection file here.")
    print("No source files, V3 results, KB records, or FAISS files were modified.")

if __name__ == "__main__":
    main()
