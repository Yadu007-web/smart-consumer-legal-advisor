
import json
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

MASTER_FILE = (
    ROOT / "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_cdrc_integrated.json"
)

GENERALQA_FILE = (
    ROOT / "data/knowledge_base/chunks/generalqa_candidate/"
    "generalqa_chunks_candidate_v4.json"
)

OUTPUT_DIR = ROOT / "data/knowledge_base/chunks/integrated"
OUTPUT_FILE = OUTPUT_DIR / "all_legal_chunks_with_generalqa_v1.json"
AUDIT_FILE = OUTPUT_DIR / "generalqa_master_integration_audit_v1.json"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_master(master):
    if not isinstance(master, list):
        raise TypeError("Master KB must be a JSON list.")

    required = {"chunk_id", "chunk_type", "text"}

    for index, chunk in enumerate(master):
        if not isinstance(chunk, dict):
            raise ValueError(f"Invalid master chunk at index {index}")

        missing = required - chunk.keys()

        if missing:
            raise ValueError(
                f"Master chunk {index} missing fields: {missing}"
            )

        if not chunk["text"].strip():
            raise ValueError(
                f"Empty master chunk: {chunk['chunk_id']}"
            )

    ids = [chunk["chunk_id"] for chunk in master]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs found in master KB.")

    return ids


def convert_generalqa(chunk):
    metadata = chunk["metadata"]

    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid metadata: {chunk.get('id')}")

    chunk_id = chunk["id"]

    if not chunk_id:
        raise ValueError("GeneralQA chunk has no ID.")

    if not chunk["text"].strip():
        raise ValueError(f"Empty GeneralQA text: {chunk_id}")

    converted = {
        "chunk_id": chunk_id,
        "chunk_type": "general_qa",
        "section_number": None,
        "section_title": metadata.get("question"),
        "chapter": None,
        "chapter_title": None,
        "text": chunk["text"],
        "footnote_ids": [],
        "source_document": "Grahak-Nyay GeneralQA",
        "source_version": metadata.get("draft_version"),
        "source_pages": None,
        "footnotes": [],
        "generalqa_metadata": metadata.copy()
    }

    return converted


def main():
    print("=" * 75)
    print("GENERALQA + MASTER KB INTEGRATION V1")
    print("=" * 75)

    master = load_json(MASTER_FILE)
    generalqa_data = load_json(GENERALQA_FILE)

    if not isinstance(generalqa_data, dict):
        raise TypeError("GeneralQA candidate must be a JSON object.")

    generalqa = generalqa_data.get("chunks")

    if not isinstance(generalqa, list):
        raise TypeError("GeneralQA chunks must be a list.")

    print("\n[1] Validating master KB...")
    master_ids = validate_master(master)

    print("Master chunks:", len(master))
    print("Unique master IDs:", len(set(master_ids)))

    print("\n[2] Validating GeneralQA...")
    generalqa_ids = [
        chunk.get("id")
        for chunk in generalqa
    ]

    if len(generalqa_ids) != len(set(generalqa_ids)):
        raise ValueError("Duplicate GeneralQA IDs found.")

    print("GeneralQA chunks:", len(generalqa))
    print("Unique GeneralQA IDs:", len(set(generalqa_ids)))

    print("\n[3] Checking cross-dataset duplicates...")
    overlap = set(master_ids) & set(generalqa_ids)

    if overlap:
        raise ValueError(
            f"Cross-dataset duplicate IDs found: {sorted(overlap)}"
        )

    print("Cross-dataset duplicate IDs: 0")

    print("\n[4] Converting GeneralQA chunks...")
    converted = [
        convert_generalqa(chunk)
        for chunk in generalqa
    ]

    print("Converted chunks:", len(converted))

    print("\n[5] Creating integrated KB...")
    integrated = master + converted

    expected_count = len(master) + len(generalqa)

    if len(integrated) != expected_count:
        raise ValueError("Unexpected integrated chunk count.")

    integrated_ids = [
        chunk["chunk_id"]
        for chunk in integrated
    ]

    if len(integrated_ids) != len(set(integrated_ids)):
        raise ValueError("Duplicate IDs in integrated KB.")

    print("Integrated chunks:", len(integrated))

    print("\n[6] Validating integrated dataset...")

    type_counts = Counter(
        chunk["chunk_type"]
        for chunk in integrated
    )

    assert type_counts["general_qa"] == 56
    assert len(integrated) == 347

    # Verify all original master chunks remain unchanged.
    for index, original in enumerate(master):
        if integrated[index] != original:
            raise ValueError(
                f"Master chunk changed at index {index}"
            )

    # Verify all GeneralQA chunks are traceable.
    generalqa_lookup = {
        chunk["id"]: chunk
        for chunk in generalqa
    }

    for converted_chunk in converted:
        original = generalqa_lookup[
            converted_chunk["chunk_id"]
        ]

        if converted_chunk["text"] != original["text"]:
            raise ValueError(
                f"GeneralQA text mismatch: {converted_chunk['chunk_id']}"
            )

        if (
            converted_chunk["generalqa_metadata"]
            != original["metadata"]
        ):
            raise ValueError(
                f"GeneralQA metadata mismatch: {converted_chunk['chunk_id']}"
            )

    print("Master preservation: PASS")
    print("GeneralQA text preservation: PASS")
    print("GeneralQA metadata preservation: PASS")
    print("Unique integrated IDs: PASS")

    print("\n[7] Writing output files...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audit = {
        "audit_name": "GeneralQA Master KB Integration Audit",
        "version": "v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "input_files": {
            "master": str(MASTER_FILE.relative_to(ROOT)),
            "generalqa": str(GENERALQA_FILE.relative_to(ROOT))
        },
        "output_file": str(OUTPUT_FILE.relative_to(ROOT)),
        "counts": {
            "master_chunks": len(master),
            "generalqa_chunks": len(generalqa),
            "integrated_chunks": len(integrated)
        },
        "chunk_type_counts": dict(type_counts),
        "checks": {
            "master_structure_valid": True,
            "master_ids_unique": True,
            "generalqa_ids_unique": True,
            "cross_dataset_duplicates": 0,
            "integrated_ids_unique": True,
            "master_chunks_unchanged": True,
            "generalqa_text_preserved": True,
            "generalqa_metadata_preserved": True,
            "expected_count_347": len(integrated) == 347
        },
        "generalqa_source_ids": generalqa_ids
    }

    # Avoid overwriting existing output files.
    if OUTPUT_FILE.exists() or AUDIT_FILE.exists():
        raise FileExistsError(
            "Output already exists. Existing files will not be overwritten."
        )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(integrated, f, indent=2, ensure_ascii=False)

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("INTEGRATION COMPLETE")
    print("=" * 75)

    print("Master chunks:", len(master))
    print("GeneralQA chunks:", len(generalqa))
    print("Integrated chunks:", len(integrated))
    print("Output:", OUTPUT_FILE)
    print("Audit:", AUDIT_FILE)
    print("Status: PASS")


if __name__ == "__main__":
    main()
