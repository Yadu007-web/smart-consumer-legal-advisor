import json
import shutil
from datetime import datetime
from pathlib import Path

from transformers import AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

FILES = [
    PROJECT_ROOT / "data/knowledge_base/chunks/cdrc_rules_2020_chunks_refined.json",
    PROJECT_ROOT / "data/knowledge_base/chunks/cdrc_rules_2020_with_amendments_chunks.json",
    PROJECT_ROOT / "data/knowledge_base/chunks/all_legal_chunks_rule_8_cdrc_integrated.json",
]

TARGET_CHUNK_ID = "CDRC_2020_R002_DA_F"

INTRODUCTION = (
    "(1) In these rules, unless the context otherwise requires,—"
)

TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 240


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def find_target(data, path):
    matches = [
        chunk for chunk in data
        if chunk.get("chunk_id") == TARGET_CHUNK_ID
    ]

    if len(matches) != 1:
        raise ValueError(
            f"{path.name}: expected exactly one target chunk, "
            f"found {len(matches)}."
        )

    chunk = matches[0]

    if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
        raise ValueError(f"{path.name}: target chunk has empty or invalid text.")

    return chunk


# ============================================================
# PREFLIGHT
# ============================================================

print("=" * 75)
print("CDRC RULE 2 INTRODUCTORY TEXT CORRECTION")
print("=" * 75)

for path in FILES:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

print("\nAll three target files exist.")

collections = {}
target_chunks = {}

for path in FILES:
    data = load_json(path)

    if not isinstance(data, list):
        raise TypeError(f"{path.name}: expected a JSON list.")

    chunk = find_target(data, path)

    collections[path] = data
    target_chunks[path] = chunk

    print(f"\n{path.name}")
    print(f"  Total chunks: {len(data)}")
    print(f"  Target chunk: {chunk['chunk_id']}")
    print(f"  Existing token_count: {chunk.get('token_count', '<absent>')}")
    print(f"  Text begins: {chunk['text'][:120]!r}")


# Confirm that all three copies contain identical original text.
original_texts = [
    target_chunks[path]["text"]
    for path in FILES
]

if len(set(original_texts)) != 1:
    raise ValueError(
        "The Rule 2 target text differs between the three files. "
        "No files have been modified. Inspect the differences first."
    )

original_text = original_texts[0]

print("\nConsistency check: all three target chunks contain identical text.")

# Determine whether the correction has already been applied.
if original_text.lstrip().startswith(INTRODUCTION):
    already_corrected = True
    corrected_text = original_text
    print("\nThe introductory text is already present.")
else:
    already_corrected = False
    corrected_text = INTRODUCTION + "\n" + original_text
    print("\nThe introductory text is missing. Correction will be applied.")


# ============================================================
# TOKENIZER VALIDATION
# ============================================================

print("\nLoading MiniLM tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

new_token_count = len(
    tokenizer.encode(
        corrected_text,
        add_special_tokens=True
    )
)

print(f"Corrected token count: {new_token_count}")
print(f"Maximum allowed tokens: {MAX_TOKENS}")

if new_token_count > MAX_TOKENS:
    raise ValueError(
        f"Corrected chunk exceeds the {MAX_TOKENS}-token limit. "
        "No files have been modified."
    )


# ============================================================
# BACKUP AND UPDATE
# ============================================================

if already_corrected:
    print("\nNo update required. Files are already corrected.")
else:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\nCreating backups...")

    for path in FILES:
        backup_path = path.with_name(
            f"{path.stem}_pre_rule2_correction_{timestamp}{path.suffix}"
        )

        shutil.copy2(path, backup_path)
        print(f"  Backup: {backup_path.name}")

    print("\nUpdating the three collections...")

    for path in FILES:
        data = collections[path]
        chunk = find_target(data, path)

        chunk["text"] = corrected_text

        # Update token_count only where the field already exists.
        # Do not introduce a new field into collections that lack it.
        if "token_count" in chunk:
            chunk["token_count"] = new_token_count

        save_json(path, data)

        print(f"  Updated: {path.name}")


# ============================================================
# POST-UPDATE VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("POST-UPDATE VALIDATION")
print("=" * 75)

validation_passed = True

for path in FILES:
    data = load_json(path)
    chunk = find_target(data, path)

    text_correct = chunk["text"] == corrected_text

    actual_tokens = len(
        tokenizer.encode(
            chunk["text"],
            add_special_tokens=True
        )
    )

    token_limit_ok = actual_tokens <= MAX_TOKENS

    stored_count = chunk.get("token_count")
    stored_count_ok = (
        stored_count is None or stored_count == actual_tokens
    )

    print(f"\n{path.name}")
    print(f"  Introductory text present: {'PASS' if chunk['text'].lstrip().startswith(INTRODUCTION) else 'FAIL'}")
    print(f"  Text matches expected correction: {'PASS' if text_correct else 'FAIL'}")
    print(f"  Actual MiniLM tokens: {actual_tokens}")
    print(f"  Within 240-token limit: {'PASS' if token_limit_ok else 'FAIL'}")
    print(f"  Stored token count: {stored_count}")
    print(f"  Stored count matches: {'PASS' if stored_count_ok else 'FAIL'}")

    if not (
        text_correct
        and chunk["text"].lstrip().startswith(INTRODUCTION)
        and token_limit_ok
        and stored_count_ok
    ):
        validation_passed = False


if not validation_passed:
    raise RuntimeError(
        "POST-UPDATE VALIDATION FAILED. "
        "Do not proceed to the next KB stage."
    )

print("\n" + "=" * 75)
print("RULE 2 CORRECTION: PASS")
print("All three collections contain the corrected text.")
print("MiniLM token counts validated.")
print("No chunk exceeds 240 tokens.")
print("=" * 75)