import json
from pathlib import Path

INPUT_FILE = Path(
    "data/knowledge_base/chunks/all_legal_chunks_rule_8_cdrc_integrated.json"
)

OUTPUT_FILE = Path(
    "data/knowledge_base/evaluation/generalqa/ecommerce_wrong_product_source_inspection.txt"
)

KEYWORDS = [
    "wrong product",
    "different product",
    "not as described",
    "description",
    "return",
    "refund",
    "replacement",
    "seller",
    "marketplace",
    "e-commerce entity",
    "grievance",
    "complaint",
    "misleading",
    "goods",
]

def load_chunks(path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ("chunks", "data", "records", "documents"):
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError(
        "Could not identify the chunk list in the integrated JSON."
    )


def get_text(chunk):
    if isinstance(chunk, str):
        return chunk

    if not isinstance(chunk, dict):
        return str(chunk)

    parts = []

    for key in (
        "text",
        "chunk_text",
        "content",
        "page_content",
        "section_text",
    ):
        value = chunk.get(key)
        if isinstance(value, str):
            parts.append(value)

    return "\n".join(parts)


def get_source_info(chunk):
    if not isinstance(chunk, dict):
        return {}

    info = {}

    for key, value in chunk.items():
        if key not in (
            "text",
            "chunk_text",
            "content",
            "page_content",
            "section_text",
        ):
            info[key] = value

    return info


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Integrated KB not found: {INPUT_FILE}"
        )

    chunks = load_chunks(INPUT_FILE)

    results = []

    for index, chunk in enumerate(chunks):
        text = get_text(chunk)
        searchable = text.lower()

        matched = [
            keyword
            for keyword in KEYWORDS
            if keyword in searchable
        ]

        # Focus on E-Commerce Rules chunks only.
        metadata = get_source_info(chunk)
        metadata_text = json.dumps(
            metadata, ensure_ascii=False
        ).lower()

        is_ecommerce = (
            "e-commerce" in metadata_text
            or "ecommerce" in metadata_text
            or "e-commerce" in searchable
            or "ecommerce" in searchable
        )

        if is_ecommerce and matched:
            results.append({
                "index": index,
                "matched_keywords": matched,
                "metadata": metadata,
                "text": text,
            })

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        f.write("E-COMMERCE WRONG-PRODUCT SOURCE INSPECTION\n")
        f.write("=" * 75 + "\n")
        f.write(f"Total KB chunks: {len(chunks)}\n")
        f.write(f"Matching E-Commerce chunks: {len(results)}\n")

        for number, item in enumerate(results, start=1):
            f.write("\n" + "=" * 75 + "\n")
            f.write(f"MATCH {number}\n")
            f.write("=" * 75 + "\n")
            f.write(f"Original index: {item['index']}\n")
            f.write(
                "Matched keywords: "
                + ", ".join(item["matched_keywords"])
                + "\n"
            )
            f.write(
                "Metadata:\n"
                + json.dumps(
                    item["metadata"],
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            f.write("\nCHUNK TEXT:\n")
            f.write(item["text"] + "\n")

    print("=" * 65)
    print("E-COMMERCE SOURCE INSPECTION")
    print("=" * 65)
    print(f"Total KB chunks: {len(chunks)}")
    print(f"Matching E-Commerce chunks: {len(results)}")
    print(f"Report saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()