import json
import re
import shutil
from pathlib import Path
from transformers import AutoTokenizer

file = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_chunks_refined.json"
)

backup = file.with_name(
    "cdrc_rules_2020_chunks_pre_semantic_refinement_backup.json"
)

if not file.exists():
    raise FileNotFoundError(file)

if not backup.exists():
    shutil.copy2(file, backup)

tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

records = json.loads(file.read_text(encoding="utf-8"))

merge_groups = {
    "CDRC_2020_R009_C01": [
        "CDRC_2020_R009_C01",
        "CDRC_2020_R009_C02",
        "CDRC_2020_R009_C03"
    ],
    "CDRC_2020_R010_C01": [
        "CDRC_2020_R010_C01",
        "CDRC_2020_R010_C02"
    ],
    "CDRC_2020_R011_C06": [
        "CDRC_2020_R011_C06",
        "CDRC_2020_R011_C07",
        "CDRC_2020_R011_C08"
    ],
    "CDRC_2020_R014_C06": [
        "CDRC_2020_R014_C06",
        "CDRC_2020_R014_C07",
        "CDRC_2020_R014_C08"
    ]
}

by_id = {r["chunk_id"]: r for r in records}

for target_id, source_ids in merge_groups.items():
    missing = [cid for cid in source_ids if cid not in by_id]
    if missing:
        raise ValueError(f"Missing chunks: {missing}")

remove_ids = {
    cid
    for source_ids in merge_groups.values()
    for cid in source_ids[1:]
}

refined = []

for record in records:
    cid = record["chunk_id"]

    if cid in remove_ids:
        continue

    if cid in merge_groups:
        source_ids = merge_groups[cid]

        parts = [
            by_id[source_id]["text"].strip()
            for source_id in source_ids
        ]

        record["text"] = " ".join(parts)

    # Remove standalone Gazette page numbers and headers.
    lines = []

    for line in record["text"].splitlines():
        stripped = line.strip()

        if re.fullmatch(r"\d{1,3}", stripped):
            continue

        if (
            "[भाग" in stripped
            and "असाधारण" in stripped
        ):
            continue

        if (
            "THE GAZETTE OF INDIA" in stripped
            and "EXTRAORDINARY" in stripped
        ):
            continue

        lines.append(line)

    record["text"] = " ".join(
        line.strip() for line in lines if line.strip()
    )

    record["token_count"] = len(
        tokenizer.encode(
            record["text"],
            add_special_tokens=True,
            truncation=False
        )
    )

    refined.append(record)

if len({r["chunk_id"] for r in refined}) != len(refined):
    raise ValueError("Duplicate IDs detected.")

if any(not r["text"].strip() for r in refined):
    raise ValueError("Empty chunk detected.")

largest = max(r["token_count"] for r in refined)

if largest > 240:
    raise ValueError(
        f"Chunk exceeds 240 tokens. Largest: {largest}"
    )

file.write_text(
    json.dumps(refined, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 70)
print("CDRC SEMANTIC CHUNK REFINEMENT")
print("=" * 70)

print("Original chunks: 63")
print("Final chunks:", len(refined))
print("Merged groups:", len(merge_groups))
print("Largest chunk:", largest)
print("Unique IDs: PASS")
print("Empty chunks: 0")
print("Token limit: PASS")
print("Backup:", backup)
print("Output:", file)
print("REFINEMENT COMPLETE")
