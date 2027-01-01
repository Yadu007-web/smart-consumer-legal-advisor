from pathlib import Path
from transformers import AutoTokenizer
import json
import re

BASE = Path("data/processed/legal_documents")
OUTPUT = Path(
    "data/knowledge_base/chunks/cdrc_amendment_chunks.json"
)

tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

MAX_TOKENS = 240

SOURCES = {
    "2022": {
        "file": BASE / "cdrc_amendment_2022_english.txt",
        "notification_number": "G.S.R. 892(E)",
        "notification_date": "20 December 2022",
        "effective_date": "21 December 2022",
        "source_pages": {
            "preamble": {"start_page": 2, "end_page": 2},
            "table": {"start_page": 2, "end_page": 3},
        },
    },
    "2023": {
        "file": BASE / "cdrc_amendment_2023_english.txt",
        "notification_number": "G.S.R. 606(E)",
        "notification_date": "17 August 2023",
        "effective_date": "17 August 2023",
        "source_pages": {
            "preamble": {"start_page": 1, "end_page": 2},
            "table": {"start_page": 2, "end_page": 3},
        },
    },
}


def token_count(text):
    return len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    )


def clean_extraction_artifacts(text):
    # Remove known Gazette page-header artefacts inserted
    # into fee rows by PDF text extraction.
    artifacts = [
        "[भा II—ण 3(i)] भााा :अाधा 3",
        "भारत का रािपत्र : असाधारण 3",
    ]

    for artifact in artifacts:
        text = text.replace(artifact, " ")

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_preamble_and_table(text):
    text = clean_extraction_artifacts(text)

    marker = "MINISTRY OF CONSUMER AFFAIRS"
    start = text.find(marker)

    if start == -1:
        raise ValueError("English notification heading missing")

    text = text[start:]

    table_position = text.find("TABLE")

    if table_position == -1:
        raise ValueError("TABLE heading missing")

    preamble = text[:table_position].strip()
    table_and_footer = text[table_position:]

    footer_match = re.search(
        r"\[F\.\s*No\.",
        table_and_footer,
        re.IGNORECASE
    )

    if not footer_match:
        raise ValueError("Notification footer boundary missing")

    table = table_and_footer[:footer_match.start()].strip()

    return preamble, table


def extract_table_header_and_rows(table):
    # Remove the table heading and column headings from the
    # row parsing area while preserving them separately.
    first_row = re.search(
        r"\(1\)\s*(?:Upto|Above)\b",
        table,
        re.IGNORECASE
    )

    if not first_row:
        raise ValueError("First fee row not found")

    header = table[:first_row.start()].strip()
    row_text = table[first_row.start():].strip()

    pattern = re.compile(
        r"\((\d{1,2})\)\s*((?:Upto|Above)\b.*?)"
        r"(?=\s*\(\d{1,2}\)\s*(?:Upto|Above)\b|$)",
        re.IGNORECASE
    )

    rows = []

    for match in pattern.finditer(row_text):
        number = int(match.group(1))
        content = match.group(2).strip()

        if 1 <= number <= 11:
            rows.append({
                "number": number,
                "text": f"({number}) {content}",
            })

    expected = list(range(1, 12))
    actual = [row["number"] for row in rows]

    if actual != expected:
        raise ValueError(
            f"Fee row sequence incorrect: {actual}"
        )

    return header, rows


def add_chunk(
    chunks,
    chunk_id,
    year,
    chunk_type,
    title,
    text,
    source_pages,
):
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        raise ValueError(f"Empty chunk: {chunk_id}")

    tokens = token_count(text)

    if tokens > MAX_TOKENS:
        raise ValueError(
            f"{chunk_id} exceeds token limit: {tokens}"
        )

    source = SOURCES[year]

    chunks.append({
        "chunk_id": chunk_id,
        "chunk_type": chunk_type,
        "rule_number": 7,
        "rule_title": "Fee for making complaints",
        "amendment_year": int(year),
        "amendment_title": (
            "Consumer Protection (Consumer Disputes "
            f"Redressal Commissions) Amendment Rules, {year}"
        ),
        "notification_number": source["notification_number"],
        "notification_date": source["notification_date"],
        "effective_date": source["effective_date"],
        "amended_provision": "Rule 7(2)",
        "source_document": (
            "Consumer Protection (Consumer Disputes "
            "Redressal Commissions) Rules"
        ),
        "source_version": f"{year} Amendment",
        "text": text,
        "token_count": tokens,
        "source_pages": source_pages,
    })


chunks = []

for year, source in SOURCES.items():
    raw_text = source["file"].read_text(encoding="utf-8")

    preamble, table = extract_preamble_and_table(raw_text)
    header, rows = extract_table_header_and_rows(table)

    # Notification preamble: preserve original amendment wording.
    add_chunk(
        chunks,
        f"CDRC_AMENDMENT_{year}_PREAMBLE",
        year,
        "legal_amendment",
        f"Rule 7(2) amendment notification, {year}",
        preamble,
        source["source_pages"]["preamble"],
    )

    if year == "2022":
        groups = [
            (
                "DISTRICT",
                "District Commission",
                range(1, 5),
            ),
            (
                "STATE",
                "State Commission",
                range(5, 7),
            ),
            (
                "NATIONAL",
                "National Commission",
                range(7, 12),
            ),
        ]

        for group_id, heading, row_range in groups:
            selected = [
                row["text"]
                for row in rows
                if row["number"] in row_range
            ]

            text = (
                f"TABLE. {heading}. "
                + " ".join(selected)
            )

            if row_range.start == 1:
                text = header + " " + text

            add_chunk(
                chunks,
                f"CDRC_AMENDMENT_2022_FEE_{group_id}",
                year,
                "consumer_commission_fee_amendment",
                f"2022 amended fee table: {heading}",
                text,
                source["source_pages"]["table"],
            )

    else:
        groups = [
            ("R01_R05", range(1, 6)),
            ("R06_R11", range(6, 12)),
        ]

        for group_id, row_range in groups:
            selected = [
                row["text"]
                for row in rows
                if row["number"] in row_range
            ]

            text = " ".join(selected)

            if row_range.start == 1:
                text = header + " " + text

            add_chunk(
                chunks,
                f"CDRC_AMENDMENT_2023_FEE_{group_id}",
                year,
                "consumer_commission_fee_amendment",
                f"2023 amended fee table, rows {group_id}",
                text,
                source["source_pages"]["table"],
            )


# Final collection validation.
ids = [chunk["chunk_id"] for chunk in chunks]

if len(ids) != len(set(ids)):
    raise ValueError("Duplicate chunk IDs detected")

if len(chunks) != 7:
    raise ValueError(
        f"Expected 7 chunks, generated {len(chunks)}"
    )

if any(chunk["token_count"] > MAX_TOKENS for chunk in chunks):
    raise ValueError("Token limit validation failed")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.write_text(
    json.dumps(chunks, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("=" * 70)
print("CDRC AMENDMENT CHUNK GENERATION")
print("=" * 70)

for chunk in chunks:
    print(
        f"{chunk['chunk_id']:<42} "
        f"{chunk['token_count']:>4} tokens"
    )

print("\nTotal chunks:", len(chunks))
print("Unique IDs: PASS")
print("Maximum token limit:", MAX_TOKENS)
print("Largest chunk:", max(c["token_count"] for c in chunks))
print("Output:", OUTPUT)
print("\nAMENDMENT CHUNK GENERATION COMPLETE")