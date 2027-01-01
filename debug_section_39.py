import json
import re
from pathlib import Path
from difflib import SequenceMatcher

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

with open(
    CHUNKS_DIR / "all_legal_chunks_section_101_integrated.json",
    "r", encoding="utf-8"
) as f:
    source = json.load(f)

with open(
    CHUNKS_DIR / "consumer_protection_act_section_39_chunks.json",
    "r", encoding="utf-8"
) as f:
    generated = json.load(f)

original = next(
    c["text"] for c in source
    if c["chunk_id"] == "CPA_2019_S039"
)

reconstructed = "\n".join(
    c["text"] for c in generated
)

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()

a = normalize(original)
b = normalize(reconstructed)

matcher = SequenceMatcher(None, a, b)

print("MISMATCH DETAILS")
print("=" * 60)

for tag, i1, i2, j1, j2 in matcher.get_opcodes():
    if tag != "equal":
        print("\nDifference type:", tag)
        print("Original:", repr(a[max(0, i1-80):i2+80]))
        print("Generated:", repr(b[max(0, j1-80):j2+80]))

print("\nOriginal length:", len(a))
print("Generated length:", len(b))