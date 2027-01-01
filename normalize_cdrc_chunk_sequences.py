import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FILES = [
    ROOT / "data/knowledge_base/chunks/cdrc_rules_2020_chunks_refined.json",
    ROOT / "data/knowledge_base/chunks/cdrc_rules_2020_with_amendments_chunks.json",
    ROOT / "data/knowledge_base/chunks/all_legal_chunks_rule_8_cdrc_integrated.json",
]

TARGET_RULES = {9, 10, 11, 14}

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

print("=" * 75)
print("CDRC CHUNK SEQUENCE METADATA NORMALIZATION")
print("=" * 75)

collections = {}

# ------------------------------------------------------------
# PREFLIGHT
# ------------------------------------------------------------

for path in FILES:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise TypeError(f"{path.name} is not a JSON list.")

    collections[path] = data

    print(f"\nLoaded {path.name}: {len(data)} chunks")

# Validate target chunks are identical across collections.
reference = {}

for path, data in collections.items():
    current = {}

    for chunk in data:
        if (
            chunk.get("chunk_type") == "consumer_commission_rule"
            and chunk.get("rule_number") in TARGET_RULES
        ):
            current[chunk["chunk_id"]] = {
                "text": chunk["text"],
                "rule_number": chunk["rule_number"],
            }

    if not reference:
        reference = current
    elif current != reference:
        raise ValueError(
            f"Target rule chunks differ in {path.name}. "
            "No files modified."
        )

print("\nCross-collection content consistency: PASS")

# ------------------------------------------------------------
# BUILD EXPECTED METADATA
# ------------------------------------------------------------

expected = {}

for rule_number in TARGET_RULES:
    rule_chunks = [
        chunk_id
        for chunk_id, info in reference.items()
        if info["rule_number"] == rule_number
    ]

    # Preserve original JSON collection order, not lexical
    # interpretation of chunk suffixes.
    ordered_ids = []

    for data in collections.values():
        if data is collections[FILES[0]]:
            ordered_ids = [
                chunk["chunk_id"]
                for chunk in data
                if chunk.get("chunk_type") == "consumer_commission_rule"
                and chunk.get("rule_number") == rule_number
            ]
            break

    if not ordered_ids:
        raise ValueError(f"No chunks found for Rule {rule_number}")

    expected[rule_number] = {
        chunk_id: (index, len(ordered_ids))
        for index, chunk_id in enumerate(ordered_ids, start=1)
    }

    print(f"\nRule {rule_number}: {len(ordered_ids)} chunks")

    for chunk_id, (sequence, total) in expected[rule_number].items():
        print(f"  {chunk_id}: sequence {sequence}/{total}")

# ------------------------------------------------------------
# BACKUPS
# ------------------------------------------------------------

for path in FILES:
    backup = path.with_name(
        f"{path.stem}_pre_sequence_normalization_{timestamp}{path.suffix}"
    )
    shutil.copy2(path, backup)
    print(f"\nBackup created: {backup.name}")

# ------------------------------------------------------------
# UPDATE
# ------------------------------------------------------------

for path, data in collections.items():

    changed = 0

    for chunk in data:
        rule_number = chunk.get("rule_number")
        chunk_id = chunk.get("chunk_id")

        if (
            chunk.get("chunk_type") == "consumer_commission_rule"
            and rule_number in TARGET_RULES
        ):
            sequence, total = expected[rule_number][chunk_id]

            if (
                chunk.get("chunk_sequence") != sequence
                or chunk.get("chunk_total") != total
            ):
                chunk["chunk_sequence"] = sequence
                chunk["chunk_total"] = total
                changed += 1

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"\nUpdated {path.name}: {changed} chunks")

# ------------------------------------------------------------
# POST-UPDATE VALIDATION
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("POST-UPDATE VALIDATION")
print("=" * 75)

for path in FILES:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    for rule_number in TARGET_RULES:
        rule_chunks = [
            chunk for chunk in data
            if chunk.get("chunk_type") == "consumer_commission_rule"
            and chunk.get("rule_number") == rule_number
        ]

        rule_chunks.sort(key=lambda x: x["chunk_sequence"])

        sequences = [x["chunk_sequence"] for x in rule_chunks]
        totals = {x["chunk_total"] for x in rule_chunks}

        expected_sequences = list(range(1, len(rule_chunks) + 1))

        assert sequences == expected_sequences, (
            f"{path.name}: Rule {rule_number} sequence validation failed."
        )

        assert totals == {len(rule_chunks)}, (
            f"{path.name}: Rule {rule_number} total validation failed."
        )

        print(
            f"{path.name} | Rule {rule_number}: PASS "
            f"({len(rule_chunks)} chunks)"
        )

print("\nSEQUENCE NORMALIZATION: PASS")