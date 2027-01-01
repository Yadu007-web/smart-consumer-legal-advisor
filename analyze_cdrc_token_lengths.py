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

# Identify the 18 actual rules.
rule_pattern = re.compile(
    r"(?m)^\s*(\d{1,2})\.\s+([^\n]+)"
)

matches = list(rule_pattern.finditer(text))

rules = []

for i, match in enumerate(matches):
    number = int(match.group(1))

    if number < 1 or number > 18:
        continue

    start = match.start()

    # Find the next numbered rule.
    next_rule = next(
        (
            m for m in matches[i + 1:]
            if int(m.group(1)) == number + 1
        ),
        None
    )

    # Rule 18 ends at Schedule I, not at Schedule I's numbered items.
    if number == 18:
        schedule = re.search(
            r"(?i)SCHEDULE\s*[-–]?\s*I",
            text[start:]
        )
        end = (
            start + schedule.start()
            if schedule
            else len(text)
        )
    else:
        end = next_rule.start() if next_rule else len(text)

    content = text[start:end].strip()

    token_count = len(
        tokenizer.encode(
            content,
            add_special_tokens=True
        )
    )

    title = match.group(2).strip()

    rules.append({
        "number": number,
        "title": title,
        "characters": len(content),
        "tokens": token_count,
        "text": content
    })

print("=" * 80)
print("CDRC RULE TOKEN-LENGTH ANALYSIS")
print("=" * 80)

print(f"{'RULE':<8}{'TOKENS':<12}{'CHARS':<12}TITLE")
print("-" * 80)

for rule in rules:
    print(
        f"{rule['number']:<8}"
        f"{rule['tokens']:<12}"
        f"{rule['characters']:<12}"
        f"{rule['title'][:65]}"
    )

print("\n" + "=" * 80)
print("SCHEDULE I TOKEN ANALYSIS")
print("=" * 80)

schedule_match = re.search(
    r"(?i)SCHEDULE\s*[-–]?\s*I",
    text
)

if schedule_match:
    schedule_text = text[schedule_match.end():].strip()

    schedule_pattern = re.compile(
        r"(?m)^\s*([1-3])\.\s+([^\n]+)"
    )

    schedule_matches = list(
        schedule_pattern.finditer(schedule_text)
    )

    for i, match in enumerate(schedule_matches):
        start = match.start()
        end = (
            schedule_matches[i + 1].start()
            if i + 1 < len(schedule_matches)
            else len(schedule_text)
        )

        content = schedule_text[start:end].strip()

        tokens = len(
            tokenizer.encode(
                content,
                add_special_tokens=True
            )
        )

        print(
            f"Schedule {match.group(1)} | "
            f"{tokens} tokens | "
            f"{len(content)} characters | "
            f"{match.group(2).strip()}"
        )

print("\n" + "=" * 80)

oversized = [
    rule for rule in rules
    if rule["tokens"] > 256
]

print("Rules exceeding 256 tokens:", len(oversized))

for rule in oversized:
    print(
        f"Rule {rule['number']}: "
        f"{rule['tokens']} tokens"
    )

print("\nTOKEN ANALYSIS COMPLETE")
