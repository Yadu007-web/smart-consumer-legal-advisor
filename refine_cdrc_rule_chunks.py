import json
import re
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent

DRAFT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "cdrc_rules_2020_chunks.json"
)

RAW_FILE = (
    ROOT / "data" / "processed" / "legal_documents"
    / "consumer_commission_rules_2020_raw.txt"
)

OUTPUT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "cdrc_rules_2020_chunks_refined.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 240

SOURCE_DOCUMENT = (
    "Consumer Protection (Consumer Disputes Redressal "
    "Commissions) Rules, 2020"
)

RULE_7_TITLE = "Fee for making complaints"


def token_count(tokenizer, text):
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        )
    )


def clean_schedule(text):
    text = re.sub(
        r"={5,}\s*PDF PAGE\s+\d+\s*={5,}",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove the Hindi Gazette page header.
    text = re.sub(
        r"\[भाग\s*II.*?असाधारण\s*\d+",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove the English Gazette page header.
    text = re.sub(
        r"\b\d+\s+THE GAZETTE OF INDIA\s*:\s*EXTRAORDINARY"
        r".*?\[PART II.*?\]",
        " ",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def make_record(
    chunk_id,
    chunk_type,
    rule_number,
    title,
    text,
    tokenizer,
    extra=None
):
    record = {
        "chunk_id": chunk_id,
        "chunk_type": chunk_type,
        "rule_number": rule_number,
        "rule_title": title,
        "text": text.strip(),
        "source_document": SOURCE_DOCUMENT,
        "source_version": "Original Rules, 2020",
        "notification_date": "15 July 2020",
        "notification_number": "G.S.R. 448(E)",
        "source_pages": {
            "start_page": 9 if rule_number == 7 else 15,
            "end_page": 11 if rule_number == 7 else 16
        },
        "token_count": token_count(tokenizer, text),
    }

    if extra:
        record.update(extra)

    return record


def get_rule7_chunks(records, tokenizer):
    lookup = {
        record["chunk_id"]: record
        for record in records
    }

    required = [
        f"CDRC_2020_R007_C{i:02d}"
        for i in range(1, 15)
    ]

    missing = [
        chunk_id for chunk_id in required
        if chunk_id not in lookup
    ]

    if missing:
        raise ValueError(
            f"Missing original Rule 7 draft chunks: {missing}"
        )

    result = []

    # Rule 7(1): fee payment procedure.
    result.append(
        make_record(
            "CDRC_2020_R007_S01",
            "consumer_commission_rule",
            7,
            RULE_7_TITLE,
            lookup["CDRC_2020_R007_C01"]["text"],
            tokenizer,
            {"sub_rule": 1}
        )
    )

    # Rule 7(2): crediting collected fees.
    credit_text = lookup["CDRC_2020_R007_C02"]["text"]

    credit_text = re.split(
        r"\bTable\b",
        credit_text,
        maxsplit=1
    )[0].strip()

    result.append(
        make_record(
            "CDRC_2020_R007_S02",
            "consumer_commission_rule",
            7,
            RULE_7_TITLE,
            credit_text,
            tokenizer,
            {"sub_rule": 2}
        )
    )

    # Original table rows grouped by Commission.
    district_rows = [
        lookup[f"CDRC_2020_R007_C{i:02d}"]["text"]
        for i in range(4, 9)
    ]

    state_rows = [
        lookup[f"CDRC_2020_R007_C{i:02d}"]["text"]
        for i in range(9, 14)
    ]

    national_rows = [
        lookup["CDRC_2020_R007_C14"]["text"]
    ]

    # Remove category labels accidentally attached to preceding rows.
    district_rows[-1] = re.sub(
        r"\s*State Commission\s*$",
        "",
        district_rows[-1],
        flags=re.IGNORECASE
    ).strip()

    state_rows[-1] = re.sub(
        r"\s*National Commission\s*$",
        "",
        state_rows[-1],
        flags=re.IGNORECASE
    ).strip()

    table_header = (
        "Table: Sl. No.; Value of goods or services paid "
        "as consideration; Amount of fee payable."
    )

    fee_groups = [
        (
            "CDRC_2020_R007_FEE_DISTRICT",
            "District Commission",
            district_rows
        ),
        (
            "CDRC_2020_R007_FEE_STATE",
            "State Commission",
            state_rows
        ),
        (
            "CDRC_2020_R007_FEE_NATIONAL",
            "National Commission",
            national_rows
        ),
    ]

    for chunk_id, category, rows in fee_groups:
        text = (
            f"Rule 7 fee table — {category}.\n"
            f"{table_header}\n"
            + "\n".join(rows)
        )

        result.append(
            make_record(
                chunk_id,
                "consumer_commission_fee_table",
                7,
                RULE_7_TITLE,
                text,
                tokenizer,
                {
                    "fee_category": category,
                    "table": "Rule 7(2) original 2020 fee table"
                }
            )
        )

    return result


def extract_schedule_sections(raw_text, tokenizer):
    # Find the actual Schedule-I heading, not the preceding
    # phrase "Schedule I to these rules".
    match = re.search(
        r"(?im)^\s*SCHEDULE\s*[-–]?\s*I\s*$",
        raw_text
    )

    if not match:
        raise ValueError("Actual SCHEDULE-I heading not found.")

    schedule = clean_schedule(raw_text[match.start():])

    heading_matches = list(
        re.finditer(
            r"(?m)^\s*([1-4])\.?\s+",
            schedule
        )
    )

    if len(heading_matches) != 4:
        raise ValueError(
            "Expected four numbered Schedule I sections; "
            f"found {len(heading_matches)}."
        )

    titles = {
        1: "Establishment of State Commissions and District Fora",
        2: "Performance of State Commission and District Commission",
        3: "Implementation of Confonet Project",
        4: "Training",
    }

    records = []

    for index, heading in enumerate(heading_matches):
        number = int(heading.group(1))

        end = (
            heading_matches[index + 1].start()
            if index + 1 < len(heading_matches)
            else len(schedule)
        )

        section_text = schedule[heading.start():end].strip()

        if number == 1:
            # Carry the Schedule identity into the first section.
            prefix = (
                "Schedule I [Rule 18] — "
                "Present position of Implementation "
                "(Quarterly Performance Report). "
                "Working of Consumer Commissions/"
                "Consumer Protection Measures.\n"
            )
            section_text = prefix + section_text

        records.append(
            make_record(
                f"CDRC_2020_SCHEDULE_I_S{number:02d}",
                "consumer_commission_schedule",
                18,
                titles[number],
                section_text,
                tokenizer,
                {
                    "schedule": "Schedule I",
                    "schedule_section": number,
                    "source_pages": {
                        "start_page": 15,
                        "end_page": 16
                    }
                }
            )
        )

    return records


def main():
    if not DRAFT_FILE.exists():
        raise FileNotFoundError(DRAFT_FILE)

    if not RAW_FILE.exists():
        raise FileNotFoundError(RAW_FILE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    original_records = json.loads(
        DRAFT_FILE.read_text(encoding="utf-8")
    )

    raw_text = RAW_FILE.read_text(encoding="utf-8")

    # Preserve everything except the old Rule 7 and Schedule I chunks.
    preserved = [
        record for record in original_records
        if record.get("rule_number") != 7
        and record.get("schedule") != "Schedule I"
    ]

    rule7_records = get_rule7_chunks(
        original_records,
        tokenizer
    )

    schedule_records = extract_schedule_sections(
        raw_text,
        tokenizer
    )

    final_records = (
        preserved
        + rule7_records
        + schedule_records
    )

    # Validate IDs.
    ids = [record["chunk_id"] for record in final_records]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs found.")

    # Validate token sizes.
    oversized = [
        record for record in final_records
        if token_count(tokenizer, record["text"]) > MAX_TOKENS
    ]

    if oversized:
        details = [
            (record["chunk_id"],
             token_count(tokenizer, record["text"]))
            for record in oversized
        ]
        raise ValueError(f"Oversized chunks: {details}")

    # Validate Rule 7 grouping.
    expected_fee_ids = {
        "CDRC_2020_R007_S01",
        "CDRC_2020_R007_S02",
        "CDRC_2020_R007_FEE_DISTRICT",
        "CDRC_2020_R007_FEE_STATE",
        "CDRC_2020_R007_FEE_NATIONAL",
    }

    actual_fee_ids = {
        record["chunk_id"]
        for record in final_records
        if record.get("rule_number") == 7
    }

    if actual_fee_ids != expected_fee_ids:
        raise ValueError(
            f"Rule 7 grouping incorrect: {actual_fee_ids}"
        )

    # Validate Schedule I.
    schedule = [
        record for record in final_records
        if record.get("schedule") == "Schedule I"
    ]

    if len(schedule) != 4:
        raise ValueError(
            f"Expected four Schedule I sections, got {len(schedule)}"
        )

    expected_sections = {1, 2, 3, 4}

    actual_sections = {
        record["schedule_section"]
        for record in schedule
    }

    if actual_sections != expected_sections:
        raise ValueError("Schedule I section numbering incorrect.")

    # Verify that the key original fee values are preserved.
    all_fee_text = " ".join(
        record["text"]
        for record in rule7_records
    )

    expected_values = [
        "five lakh",
        "ten lakhs",
        "twenty lakhs",
        "fifty lakh",
        "one crore",
        "two crore",
        "four crore",
        "six crore",
        "eight crore",
        "ten crore",
        "7500",
    ]

    missing_values = [
        value for value in expected_values
        if value.lower() not in all_fee_text.lower()
    ]

    if missing_values:
        raise ValueError(
            f"Fee table values missing: {missing_values}"
        )

    OUTPUT_FILE.write_text(
        json.dumps(final_records, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("=" * 75)
    print("REFINED CDRC CHUNK VALIDATION")
    print("=" * 75)
    print("Original draft chunks:", len(original_records))
    print("Preserved unaffected chunks:", len(preserved))
    print("New Rule 7 chunks:", len(rule7_records))
    print("Schedule I sections:", len(schedule_records))
    print("Final total chunks:", len(final_records))
    print("Unique IDs: PASS")
    print("Token limit:", MAX_TOKENS)
    print(
        "Largest chunk:",
        max(token_count(tokenizer, r["text"]) for r in final_records)
    )
    print("Rule 7 fee categories: PASS")
    print("Schedule I sections 1-4: PASS")
    print("Fee values presence: PASS")
    print("\nNew Rule 7 chunks:")

    for record in rule7_records:
        print(
            record["chunk_id"],
            "|",
            token_count(tokenizer, record["text"]),
            "tokens"
        )

    print("\nSchedule I sections:")

    for record in schedule_records:
        print(
            record["chunk_id"],
            "|",
            token_count(tokenizer, record["text"]),
            "tokens"
        )

    print("\nOutput:", OUTPUT_FILE)
    print("REFINEMENT COMPLETE — NOT INTEGRATED INTO MASTER KB")


if __name__ == "__main__":
    main()

