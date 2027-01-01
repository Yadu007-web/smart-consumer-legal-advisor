import re
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data/processed/legal_documents/"
    "consumer_commission_rules_2020_raw.txt"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

text = INPUT_FILE.read_text(encoding="utf-8")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

rule_pattern = re.compile(
    r"(?m)^\s*(\d{1,2})\.\s+([^\n]+)"
)

matches = list(rule_pattern.finditer(text))

target_rules = {2, 7, 9, 10, 11, 12, 14}

print("=" * 85)
print("CDRC SUB-RULE BOUNDARY INSPECTION")
print("=" * 85)

for i, match in enumerate(matches):
    number = int(match.group(1))

    if number not in target_rules:
        continue

    start = match.start()

    next_rule = next(
        (
            m for m in matches[i + 1:]
            if int(m.group(1)) == number + 1
        ),
        None
    )

    end = next_rule.start() if next_rule else len(text)

    content = text[start:end].strip()

    # Identify numbered sub-rules such as (1), (2), (3).
    sub_pattern = re.compile(
        r"(?<!\w)\((\d{1,2})\)"
    )

    sub_matches = list(sub_pattern.finditer(content))

    print("\n" + "=" * 85)
    print(f"RULE {number}: {match.group(2).strip()}")
    print("Total tokens:", len(tokenizer.encode(content)))
    print("Sub-rule markers found:", len(sub_matches))

    for j, sub in enumerate(sub_matches):
        sub_start = sub.start()

        sub_end = (
            sub_matches[j + 1].start()
            if j + 1 < len(sub_matches)
            else len(content)
        )

        sub_text = content[sub_start:sub_end].strip()

        tokens = len(
            tokenizer.encode(
                sub_text,
                add_special_tokens=True
            )
        )

        print(
            f"\nSub-rule ({sub.group(1)})"
            f" | {tokens} tokens"
        )

        print(
            sub_text[:450].replace("\n", " ")
        )

    if not sub_matches:
        print("No numbered sub-rule markers detected.")
        print(content[:1200])

print("\n" + "=" * 85)
print("BOUNDARY INSPECTION COMPLETE")
