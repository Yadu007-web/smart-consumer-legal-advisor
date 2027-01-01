from pathlib import Path
import json
import shutil
from datetime import datetime

MASTER = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_integrated.json"
)

CDRC = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

OUTPUT = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_cdrc_integrated.json"
)

BACKUP = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_pre_cdrc_backup.json"
)


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


print("=" * 75)
print("CDRC → MASTER KNOWLEDGE BASE INTEGRATION")
print("=" * 75)

# --------------------------------------------------
# 1. Check source files
# --------------------------------------------------

if not MASTER.exists():
    raise FileNotFoundError(f"Master KB not found: {MASTER}")

if not CDRC.exists():
    raise FileNotFoundError(f"CDRC collection not found: {CDRC}")

master_chunks = load_json(MASTER)
cdrc_chunks = load_json(CDRC)

print("\nSOURCE COLLECTIONS")
print("-" * 75)
print("Master chunks:", len(master_chunks))
print("CDRC chunks:", len(cdrc_chunks))

if not isinstance(master_chunks, list):
    raise TypeError("Master KB must contain a JSON list.")

if not isinstance(cdrc_chunks, list):
    raise TypeError("CDRC collection must contain a JSON list.")

# --------------------------------------------------
# 2. Validate source chunk IDs
# --------------------------------------------------

master_ids = [c.get("chunk_id") for c in master_chunks]
cdrc_ids = [c.get("chunk_id") for c in cdrc_chunks]

if None in master_ids or None in cdrc_ids:
    raise ValueError("A source chunk is missing chunk_id.")

if len(master_ids) != len(set(master_ids)):
    raise ValueError("Duplicate IDs already exist in master KB.")

if len(cdrc_ids) != len(set(cdrc_ids)):
    raise ValueError("Duplicate IDs already exist in CDRC collection.")

overlap = set(master_ids) & set(cdrc_ids)

if overlap:
    raise ValueError(
        "Chunk ID collision detected:\n"
        + "\n".join(sorted(overlap))
    )

print("\nSource ID validation: PASS")
print("Cross-collection ID collisions: NONE")

# --------------------------------------------------
# 3. Validate CDRC legal text and token counts
# --------------------------------------------------

invalid_cdrc = []

for chunk in cdrc_chunks:
    if not chunk.get("text", "").strip():
        invalid_cdrc.append(chunk.get("chunk_id"))

    if not isinstance(chunk.get("token_count"), int):
        invalid_cdrc.append(chunk.get("chunk_id"))

    if chunk.get("token_count", 0) > 240:
        invalid_cdrc.append(chunk.get("chunk_id"))

if invalid_cdrc:
    raise ValueError(
        "Invalid CDRC chunks:\n"
        + "\n".join(invalid_cdrc)
    )

print("CDRC text/token validation: PASS")

# --------------------------------------------------
# 4. Prepare combined collection in memory
# --------------------------------------------------

combined = master_chunks + cdrc_chunks

expected_count = len(master_chunks) + len(cdrc_chunks)

combined_ids = [c["chunk_id"] for c in combined]

if len(combined) != expected_count:
    raise ValueError("Unexpected combined chunk count.")

if len(combined_ids) != len(set(combined_ids)):
    raise ValueError("Duplicate IDs detected after combination.")

print("\nINTEGRATION PREVIEW")
print("-" * 75)
print("Master:", len(master_chunks))
print("CDRC:", len(cdrc_chunks))
print("Expected total:", expected_count)
print("Actual total:", len(combined))

# --------------------------------------------------
# 5. Create master backup
# --------------------------------------------------

if BACKUP.exists():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    BACKUP = BACKUP.with_name(
        f"{BACKUP.stem}_{timestamp}{BACKUP.suffix}"
    )

shutil.copy2(MASTER, BACKUP)

print("\nBackup created:", BACKUP)

# --------------------------------------------------
# 6. Save integrated collection
# --------------------------------------------------

save_json(OUTPUT, combined)

# --------------------------------------------------
# 7. Reload and validate saved output
# --------------------------------------------------

saved = load_json(OUTPUT)

saved_ids = [c.get("chunk_id") for c in saved]

checks = {
    "Expected total chunk count": len(saved) == 291,
    "All chunk IDs unique": len(saved_ids) == len(set(saved_ids)),
    "All original master chunks retained": (
        saved[:len(master_chunks)] == master_chunks
    ),
    "All CDRC chunks appended": (
        saved[len(master_chunks):] == cdrc_chunks
    ),
    "No empty legal text": all(
        c.get("text", "").strip() for c in saved
    ),
    "Master source unchanged": (
        load_json(MASTER) == master_chunks
    ),
    "CDRC source unchanged": (
        load_json(CDRC) == cdrc_chunks
    ),
}

print("\nFINAL INTEGRATION AUDIT")
print("=" * 75)

for description, result in checks.items():
    print(f"{description}: {'PASS' if result else 'FAIL'}")

if not all(checks.values()):
    OUTPUT.unlink(missing_ok=True)
    raise RuntimeError(
        "Integration validation failed. "
        "The generated output was removed."
    )

print("\nINTEGRATION COMPLETE")
print("Output:", OUTPUT)
print("Total chunks:", len(saved))
print("Master backup:", BACKUP)
print("\nMASTER + CDRC INTEGRATION: PASS")