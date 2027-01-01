import re
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent

file = (
    ROOT / "data/processed/legal_documents/"
    "consumer_commission_rules_2020_raw.txt"
)

text = file.read_text(encoding="utf-8")
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

start = re.search(
    r"(?m)^\s*2\.\s+Definitions",
    text,
    re.IGNORECASE
)

end = re.search(
    r"(?m)^\s*3\.\s+Working days",
    text,
    re.IGNORECASE
)

if not start or not end:
    raise ValueError("Could not locate Rule 2 boundaries.")

rule2 = text[start.start():end.start()].strip()

# Find alphabetic definition labels at the beginning of lines.
pattern = re.compile(
    r"(?m)^[ \t]*\(([a-l])\)[ \t]*"
)

matches = list(pattern.finditer(rule2))

print("=" * 75)
print("RULE 2 DEFINITION ANALYSIS")
print("=" * 75)

for i, match in enumerate(matches):
    definition_start = match.start()

    definition_end = (
        matches[i + 1].start()
        if i + 1 < len(matches)
        else len(rule2)
    )

    content = rule2[definition_start:definition_end].strip()

    tokens = len(
        tokenizer.encode(
            content,
            add_special_tokens=True
        )
    )

    print(
        f"\nDefinition ({match.group(1)})"
        f" | {tokens} tokens"
    )
    print(content[:350].replace("\n", " "))

print("\n" + "=" * 75)
print("DEFINITION COUNT:", len(matches))
print("RULE 2 TOTAL TOKENS:", len(tokenizer.encode(rule2)))
print("DEFINITION ANALYSIS COMPLETE")
