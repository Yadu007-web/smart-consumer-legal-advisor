import json
import re
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "processed" / "legal_documents"
    / "consumer_commission_rules_2020_raw.txt"
)

OUTPUT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "cdrc_rules_2020_chunks.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Keep a safety margin below the model's 256-token limit.
MAX_TOKENS = 240

SOURCE_DOCUMENT = (
    "Consumer Protection (Consumer Disputes Redressal "
    "Commissions) Rules, 2020"
)

RULE_TITLES = {
    1: "Short title and commencement",
    2: "Definitions",
    3: "Working days and office hours of National Commission",
    4: "Seal and emblem",
    5: "Sitting of National Commission",
    6: "Manner of authentication of goods by National Commission for analysis and testing",
    7: "Fee for making complaints",
    8: "Manner of filing complaints electronically",
    9: "Additional powers of National Commission, State Commission and District Commission",
    10: "Credit of amount payable for loss or injury suffered by consumers who are not identifiable",
    11: "Procedure for filing and hearing of appeal before State Commission",
    12: "Procedure in respect of complaints before National Commission",
    13: "Appeals before National Commission",
    14: "Procedure for filing and hearing of appeal before National Commission",
    15: "Number of Members in National Commission",
    16: "Sitting of National Commission and signing of orders",
    17: "Manner of depositing amount in appeals before Supreme Court",
    18: "Furnishing of information by State Commission",
}


def clean_text(text):
    """Remove extraction artefacts without rewriting legal wording."""

    text = re.sub(
        r"={5,}\s*PDF PAGE\s+\d+\s*={5,}",
        " ",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"THE GAZETTE OF INDIA\s*:?\s*EXTRAORDINARY.*",
        " ",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def count_tokens(tokenizer, text):
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        )
    )


def split_at_positions(text, positions):
    positions = sorted(set(positions))
    parts = []

    for i, start in enumerate(positions):
        end = (
            positions[i + 1]
            if i + 1 < len(positions)
            else len(text)
        )

        part = text[start:end].strip()

        if part:
            parts.append(part)

    return parts


def find_marker_positions(text, pattern):
    return [
        match.start()
        for match in re.finditer(pattern, text, re.MULTILINE)
    ]


def split_oversized(text, tokenizer):
    """
    Split long provisions at legal paragraph/clause boundaries.
    If necessary, fall back to sentence and word boundaries.
    All original non-whitespace text is retained.
    """

    text = text.strip()

    if count_tokens(tokenizer, text) <= MAX_TOKENS:
        return [text]

    patterns = [
        # Alphabetic clauses: (a), (b), ...
        r"(?m)^[ \t]*\([a-z]\)[ \t]+",

        # Numbered sub-paragraphs.
        r"(?m)^[ \t]*\(\d+\)[ \t]+",

        # Numbered paragraphs.
        r"(?m)^[ \t]*\d+\.[ \t]+",

        # Paragraph boundaries.
        r"\n\s*\n",

        # Sentence boundaries.
        r"(?<=[.;:])\s+",
    ]

    for pattern in patterns:
        positions = find_marker_positions(text, pattern)

        if len(positions) < 2:
            continue

        parts = split_at_positions(text, positions)

        # Keep the first part's opening text if the first marker
        # does not begin at position zero.
        if positions[0] > 0:
            parts.insert(0, text[:positions[0]].strip())

        if len(parts) > 1 and all(
            count_tokens(tokenizer, part) < count_tokens(tokenizer, text)
            for part in parts
        ):
            result = []

            for part in parts:
                result.extend(split_oversized(part, tokenizer))

            return result

    # Last-resort split at word boundaries.
    words = text.split()
    result = []
    current = []

    for word in words:
        candidate = " ".join(current + [word])

        if current and count_tokens(tokenizer, candidate) > MAX_TOKENS:
            result.append(" ".join(current))
            current = [word]
        else:
            current.append(word)

    if current:
        result.append(" ".join(current))

    return result


def extract_rules(text):
    """Locate all 18 numbered rule headings."""

    matches = list(
        re.finditer(
            r"(?m)^[ \t]*(1[0-8]|[1-9])\.[ \t]+",
            text
        )
    )

    rules = {}

    for i, match in enumerate(matches):
        number = int(match.group(1))

        if number not in RULE_TITLES:
            continue

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        if number in rules:
            continue

        rules[number] = text[match.start():end].strip()

    return rules


def extract_rule2_chunks(rule_text, tokenizer):
    """Preserve the 12 definitions and sub-rule (2)."""

    chunks = []

    definition_pattern = re.compile(
        r"(?m)^[ \t]*\(([a-l])\)[ \t]*"
    )

    matches = list(definition_pattern.finditer(rule_text))

    if len(matches) != 12:
        raise ValueError(
            "Rule 2: expected 12 definitions (a)-(l), "
            f"but found {len(matches)}."
        )

    groups = [
        ("a", "f"),
        ("g", "g"),
        ("h", "l"),
    ]

    for first, last in groups:
        start_index = ord(first) - ord("a")
        end_index = ord(last) - ord("a")

        start = matches[start_index].start()

        end = (
            matches[end_index + 1].start()
            if end_index + 1 < len(matches)
            else len(rule_text)
        )

        content = rule_text[start:end].strip()

        # The final definition may be followed by sub-rule (2).
        if last == "l":
            content = re.split(
                r"\(\s*2\s*\)\s*The words and expressions",
                content,
                maxsplit=1,
                flags=re.IGNORECASE
            )[0].strip()

        parts = split_oversized(content, tokenizer)

        for part_index, part in enumerate(parts, start=1):
            chunks.append({
                "suffix": f"D{first.upper()}_{last.upper()}",
                "text": part,
                "definition_labels": (
                    [chr(code) for code in range(
                        ord(first), ord(last) + 1
                    )]
                ),
                "part": part_index,
            })

    subrule_match = re.search(
        r"\(\s*2\s*\)\s*The words and expressions.*",
        rule_text,
        flags=re.IGNORECASE | re.DOTALL
    )

    if not subrule_match:
        raise ValueError("Could not locate Rule 2 sub-rule (2).")

    chunks.append({
        "suffix": "S02",
        "text": subrule_match.group(0).strip(),
        "sub_rule": 2,
    })

    return chunks


def make_chunk(
    chunk_id,
    chunk_type,
    rule_number,
    text,
    tokenizer,
    extra=None
):
    record = {
        "chunk_id": chunk_id,
        "chunk_type": chunk_type,
        "rule_number": rule_number,
        "rule_title": RULE_TITLES.get(rule_number),
        "text": text.strip(),
        "source_document": SOURCE_DOCUMENT,
        "source_version": "Original Rules, 2020",
        "notification_date": "15 July 2020",
        "notification_number": "G.S.R. 448(E)",
        "source_pages": {
            "start_page": 9,
            "end_page": 16
        },
        "token_count": count_tokens(tokenizer, text),
    }

    if extra:
        record.update(extra)

    return record


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    raw_text = INPUT_FILE.read_text(encoding="utf-8")
    text = clean_text(raw_text)

    rules = extract_rules(text)

    missing = sorted(set(RULE_TITLES) - set(rules))

    if missing:
        raise ValueError(
            f"Could not extract these rules: {missing}"
        )

    print(f"Rules located: {len(rules)}")

    records = []

    for number in range(1, 19):
        rule_text = rules[number]

        if number == 2:
            rule_chunks = extract_rule2_chunks(
                rule_text,
                tokenizer
            )

            for item in rule_chunks:
                chunk_id = (
                    f"CDRC_2020_R002_{item['suffix']}"
                )

                records.append(
                    make_chunk(
                        chunk_id,
                        "consumer_commission_rule",
                        number,
                        item["text"],
                        tokenizer,
                        {
                            key: value
                            for key, value in item.items()
                            if key not in {"suffix", "text"}
                        }
                    )
                )

            continue

        parts = split_oversized(rule_text, tokenizer)

        for index, part in enumerate(parts, start=1):
            chunk_id = (
                f"CDRC_2020_R{number:03d}"
                if len(parts) == 1
                else f"CDRC_2020_R{number:03d}_C{index:02d}"
            )

            records.append(
                make_chunk(
                    chunk_id,
                    "consumer_commission_rule",
                    number,
                    part,
                    tokenizer,
                    {
                        "chunk_sequence": index,
                        "chunk_total": len(parts),
                    }
                )
            )

    # Extract Schedule I separately.
    schedule_match = re.search(
        r"(?i)SCHEDULE\s+I",
        text
    )

    if not schedule_match:
        raise ValueError("Schedule I was not found.")

    schedule_text = text[schedule_match.start():].strip()

    schedule_parts = split_oversized(
        schedule_text,
        tokenizer
    )

    for index, part in enumerate(schedule_parts, start=1):
        records.append(
            make_chunk(
                f"CDRC_2020_SCHEDULE_I_C{index:02d}",
                "consumer_commission_schedule",
                18,
                part,
                tokenizer,
                {
                    "schedule": "Schedule I",
                    "chunk_sequence": index,
                    "chunk_total": len(schedule_parts),
                }
            )
        )

    # Validation.
    ids = [item["chunk_id"] for item in records]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    oversized = [
        item for item in records
        if item["token_count"] > MAX_TOKENS
    ]

    empty = [
        item for item in records
        if not item["text"].strip()
    ]

    if oversized:
        raise ValueError(
            "Chunks exceed the token limit: "
            + ", ".join(
                f"{item['chunk_id']}={item['token_count']}"
                for item in oversized
            )
        )

    if empty:
        raise ValueError("Empty chunks detected.")

    # Ensure all twelve Rule 2 definitions are represented.
    rule2_text = " ".join(
        item["text"]
        for item in records
        if item["rule_number"] == 2
    )

    missing_definitions = [
        letter for letter in "abcdefghijkl"
        if not re.search(
            rf"\({letter}\)",
            rule2_text,
            re.IGNORECASE
        )
    ]

    if missing_definitions:
        raise ValueError(
            f"Missing Rule 2 definitions: {missing_definitions}"
        )

    OUTPUT_FILE.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("CDRC DRAFT CHUNK GENERATION")
    print("=" * 70)
    print("Rules extracted:", len(rules))
    print("Total chunks:", len(records))
    print("Maximum tokens allowed:", MAX_TOKENS)
    print(
        "Largest chunk:",
        max(item["token_count"] for item in records)
    )
    print("Duplicate IDs: None")
    print("Empty chunks: None")
    print("Oversized chunks: None")
    print("Rule 2 definitions: a-l verified")
    print("Output:", OUTPUT_FILE)
    print("\nChunk breakdown:")

    for item in records:
        print(
            f"{item['chunk_id']:<38}"
            f"{item['token_count']:>5} tokens"
        )

    print("\nDRAFT GENERATION COMPLETE")
    print("This file has NOT been integrated into the master KB.")


if __name__ == "__main__":
    main()
