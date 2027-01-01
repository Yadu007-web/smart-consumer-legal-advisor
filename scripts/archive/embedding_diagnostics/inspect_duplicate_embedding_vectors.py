import json
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = ROOT / "data/knowledge_base/chunks/integrated/all_legal_chunks_with_generalqa_embedding_v3.json"

EMBEDDINGS_FILE = ROOT / "data/knowledge_base/embeddings/integrated_v1/embeddings.npy"

INDEX_FILE = ROOT / "data/knowledge_base/embeddings/integrated_v1/embedding_index.json"


def main():

    print("=" * 75)
    print("DUPLICATE EMBEDDING INVESTIGATION")
    print("=" * 75)

    with open(DATASET_FILE, encoding="utf-8") as f:
        records = json.load(f)

    with open(INDEX_FILE, encoding="utf-8") as f:
        index = json.load(f)

    embeddings = np.load(EMBEDDINGS_FILE, allow_pickle=False)

    source_map = {
        r["chunk_id"]: r
        for r in records
    }

    vector_groups = defaultdict(list)

    for row, vector in enumerate(embeddings):

        digest = hashlib.sha256(
            vector.tobytes()
        ).hexdigest()

        vector_groups[digest].append(row)

    duplicate_groups = [
        rows for rows in vector_groups.values()
        if len(rows) > 1
    ]

    print("\nDuplicate vector groups:", len(duplicate_groups))

    for group_number, rows in enumerate(duplicate_groups, 1):

        print("\n" + "-" * 75)
        print("DUPLICATE GROUP", group_number)

        for row in rows:

            item = index[row]
            cid = item["chunk_id"]
            source = source_map[cid]

            print("\nRow:", row)
            print("Chunk ID:", cid)
            print("Chunk type:", source.get("chunk_type"))
            print("Source document:", source.get("source_document"))
            print("Parent ID:", source.get("parent_chunk_id"))
            print("Text SHA256:", item.get("text_sha256"))
            print("Text:")
            print(source["text"])

        texts = [
            source_map[index[row]["chunk_id"]]["text"]
            for row in rows
        ]

        print("\nAll texts exactly identical:", len(set(texts)) == 1)

        source_documents = {
            source_map[index[row]["chunk_id"]].get("source_document")
            for row in rows
        }

        chunk_ids = [
            index[row]["chunk_id"]
            for row in rows
        ]

        print("Different chunk IDs:", len(set(chunk_ids)) > 1)
        print("Source documents:", source_documents)

    print("\n" + "=" * 75)
    print("INVESTIGATION COMPLETE")
    print("=" * 75)


if __name__ == "__main__":
    main()