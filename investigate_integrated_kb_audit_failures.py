import json
from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer

MASTER = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_integrated.json"
)

CDRC = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


master = load(MASTER)
cdrc = load(CDRC)

print("=" * 85)
print("INTEGRATED KB AUDIT FAILURE INVESTIGATION")
print("=" * 85)


# ============================================================
# 1. MASTER PAGE-RANGE FORMAT DISTRIBUTION
# ============================================================

print("\n1. MASTER PAGE-RANGE FORMAT DISTRIBUTION")
print("-" * 85)

formats = Counter()
invalid = []

for chunk in master:
    pages = chunk.get("source_pages")

    if not isinstance(pages, dict):
        formats["NOT_A_DICTIONARY"] += 1
        invalid.append((chunk.get("chunk_id"), pages))
        continue

    keys = frozenset(pages.keys())

    if keys == frozenset({"start", "end"}):
        formats["start/end"] += 1

        start = pages["start"]
        end = pages["end"]

    elif keys == frozenset({"start_page", "end_page"}):
        formats["start_page/end_page"] += 1

        start = pages["start_page"]
        end = pages["end_page"]

    else:
        formats[f"OTHER: {sorted(keys)}"] += 1
        invalid.append((chunk.get("chunk_id"), pages))
        continue

    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(end, int)
        or isinstance(end, bool)
        or start <= 0
        or end < start
    ):
        invalid.append((chunk.get("chunk_id"), pages))


for fmt, count in formats.items():
    print(f"{fmt}: {count}")

print("\nInvalid page ranges:", len(invalid))

for item in invalid[:20]:
    print(item)

print("\nRepresentative examples:")

for chunk in master:
    pages = chunk.get("source_pages")

    if isinstance(pages, dict):
        print(
            chunk.get("chunk_id"),
            "|",
            pages
        )

        if chunk == master[9]:
            break


# ============================================================
# 2. TOKENIZER CONFIGURATION
# ============================================================

print("\n" + "=" * 85)
print("2. TOKENIZER CONFIGURATION")
print("=" * 85)

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

print("Tokenizer:", TOKENIZER_NAME)
print("Tokenizer class:", tokenizer.__class__.__name__)
print("Model maximum length:", tokenizer.model_max_length)
print("Special tokens:", tokenizer.special_tokens_map)
print("Number of special tokens:", tokenizer.num_special_tokens_to_add())


# ============================================================
# 3. TOKEN COUNT COMPARISON
# ============================================================

print("\n" + "=" * 85)
print("3. TOKEN COUNT COMPARISON")
print("=" * 85)

difference_counts = Counter()
mismatches = []

for chunk in cdrc:
    text = chunk["text"]
    stored = chunk["token_count"]

    without_special = len(
        tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )

    with_special = len(
        tokenizer.encode(
            text,
            add_special_tokens=True
        )
    )

    difference = stored - without_special

    difference_counts[difference] += 1

    if stored != without_special:
        mismatches.append({
            "chunk_id": chunk["chunk_id"],
            "stored": stored,
            "without_special": without_special,
            "with_special": with_special,
            "difference": difference,
            "special_tokens_match": stored == with_special,
        })


print("Difference distribution (stored - no-special-token count):")

for difference, count in sorted(difference_counts.items()):
    print(f"{difference}: {count} chunks")

print("\nTotal mismatches:", len(mismatches))

print("\nFirst 30 mismatches:")

for item in mismatches[:30]:
    print(item)


# ============================================================
# 4. CHECK WHETHER STORED COUNTS USE A CONSISTENT METHOD
# ============================================================

print("\n" + "=" * 85)
print("4. TOKEN COUNT METHOD CONSISTENCY")
print("=" * 85)

matches_without = 0
matches_with = 0

for chunk in cdrc:
    text = chunk["text"]
    stored = chunk["token_count"]

    count_without = len(
        tokenizer.encode(text, add_special_tokens=False)
    )

    count_with = len(
        tokenizer.encode(text, add_special_tokens=True)
    )

    if stored == count_without:
        matches_without += 1

    if stored == count_with:
        matches_with += 1


print("Matches without special tokens:", matches_without)
print("Matches with special tokens:", matches_with)
print("Total chunks:", len(cdrc))


# ============================================================
# 5. CHECK TOKEN COUNT LIMIT UNDER BOTH METHODS
# ============================================================

print("\n" + "=" * 85)
print("5. TOKEN LIMIT CHECK")
print("=" * 85)

max_without = 0
max_with = 0
max_without_id = None
max_with_id = None

for chunk in cdrc:
    text = chunk["text"]

    count_without = len(
        tokenizer.encode(text, add_special_tokens=False)
    )

    count_with = len(
        tokenizer.encode(text, add_special_tokens=True)
    )

    if count_without > max_without:
        max_without = count_without
        max_without_id = chunk["chunk_id"]

    if count_with > max_with:
        max_with = count_with
        max_with_id = chunk["chunk_id"]


print("Maximum without special tokens:", max_without)
print("Chunk:", max_without_id)

print("Maximum with special tokens:", max_with)
print("Chunk:", max_with_id)

print("\nInvestigation complete.")