import json
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

KB_PATH = (
    ROOT / "data" / "knowledge_base" / "chunks" /
    "integrated" /
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_PATH = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_2" /
    "legal_source_inspection_v1.txt"
)


# ============================================================
# TARGET EVIDENCE
# ============================================================

TARGET_IDS = [

    # Section 2 definitions
    "CPA_2019_S002_D002_C01",
    "CPA_2019_S002_D005_C01",

    "CPA_2019_S002_D006_C01",
    "CPA_2019_S002_D006_C02",
    "CPA_2019_S002_D006_C03",

    "CPA_2019_S002_D008_C01",
    "CPA_2019_S002_D010_C01",
    "CPA_2019_S002_D022_C01",
    "CPA_2019_S002_D023_C01",
    "CPA_2019_S002_D034_C01",
    "CPA_2019_S002_D035_C01",
    "CPA_2019_S002_D037_C02",
    "CPA_2019_S002_D047_C09",

    # Section 39
    *[
        f"CPA_2019_S039_C{i:02d}"
        for i in range(1, 8)
    ],

    # Product liability
    "CPA_2019_S082",
    "CPA_2019_S083",
    "CPA_2019_S084",
    "CPA_2019_S085",

    "CPA_2019_S086__V2EMB01",
    "CPA_2019_S086__V2EMB02",

    "CPA_2019_S087__V2EMB01",
    "CPA_2019_S087__V2EMB02",
]


# ============================================================
# HELPERS
# ============================================================

def get_chunk_id(record):

    metadata = record.get("metadata", {})

    return (
        record.get("chunk_id")
        or record.get("id")
        or metadata.get("chunk_id")
    )


def get_metadata(record):

    metadata = record.get("metadata", {})

    return json.dumps(
        metadata,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# LOAD KB
# ============================================================

def load_kb():

    print("Loading integrated knowledge base...")

    with open(
        KB_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        records = json.load(f)

    lookup = {}

    for record in records:

        chunk_id = get_chunk_id(record)

        if chunk_id:
            lookup[chunk_id] = record

    return lookup


# ============================================================
# INSPECT
# ============================================================

def inspect_sources(lookup):

    output = []

    missing = []

    output.append("=" * 85)
    output.append("LEGAL SOURCE INSPECTION — GROUNDED GENERATION V1")
    output.append("=" * 85)

    output.append(
        "\nPurpose: Inspect exact statutory evidence used "
        "in Grounded Generation V6.2."
    )

    output.append(
        "\nNo source text is modified by this script."
    )

    for chunk_id in TARGET_IDS:

        output.append("\n" + "=" * 85)
        output.append(f"CHUNK ID: {chunk_id}")
        output.append("=" * 85)

        record = lookup.get(chunk_id)

        if record is None:

            output.append("STATUS: MISSING FROM KNOWLEDGE BASE")
            missing.append(chunk_id)

            continue

        output.append("STATUS: FOUND")

        output.append("\nMETADATA:")
        output.append(get_metadata(record))

        output.append("\nTEXT:")
        output.append(
            record.get("text", "[NO TEXT FIELD]")
        )

        output.append("\n")

    output.append("\n" + "=" * 85)
    output.append("INSPECTION SUMMARY")
    output.append("=" * 85)

    output.append(
        f"Requested chunks: {len(TARGET_IDS)}"
    )

    output.append(
        f"Found chunks: {len(TARGET_IDS) - len(missing)}"
    )

    output.append(
        f"Missing chunks: {len(missing)}"
    )

    if missing:

        output.append("\nMISSING IDS:")

        for chunk_id in missing:
            output.append(chunk_id)

    return "\n".join(output)


# ============================================================
# MAIN
# ============================================================

def main():

    lookup = load_kb()

    report = inspect_sources(lookup)

    print(report)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(report)

    print("\nInspection report saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()