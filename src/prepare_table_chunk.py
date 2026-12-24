
import json
from pathlib import Path


# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT_PATH = Path(
    "data/processed/validated_table.json"
)

OUTPUT_PATH = Path(
    "data/processed/table_chunks.json"
)


# ==================================================
# 2. LOAD VALIDATED TABLE
# ==================================================

with open(INPUT_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)


# ==================================================
# 3. HELPER FUNCTION
# ==================================================

def get_cell(record, column):
    """Return a cell's value and validation status."""

    cell = record["cells"].get(column, {})

    return (
        cell.get("value", "").strip(),
        cell.get("validation_status", "missing")
    )


# ==================================================
# 4. CONVERT EACH DATASET INTO A CHUNK
# ==================================================

chunks = []

for record in data["records"]:

    dataset = record["dataset"]

    cells = record["cells"]

    # Extract values.
    fields = {}

    for column, cell in cells.items():

        value = cell.get("value", "").strip()

        if value:
            fields[column] = value

    # Determine whether any important cell needs review.
    review_fields = [
        column
        for column, cell in cells.items()
        if cell.get("validation_status") == "needs_review"
    ]

    # Build readable text for embedding and retrieval.
    content_parts = [
        f"Dataset: {dataset}"
    ]

    for column, value in fields.items():

        if column in {"Dataset", "Unassigned"}:
            continue

        content_parts.append(
            f"{column}: {value}"
        )

    content = "\n".join(content_parts)

    chunk = {
        "chunk_id": f"page3_dataset_{dataset}",

        "content": content,

        "metadata": {
            "source_file": record["source"]["file"],
            "page": record["source"]["page"],
            "table_title": record["source"]["table_title"],
            "dataset": dataset,
            "content_type": "table_row",
            "review_required": bool(review_fields),
            "review_fields": review_fields
        },

        "fields": fields
    }

    chunks.append(chunk)


# ==================================================
# 5. SAVE CHUNKS
# ==================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        chunks,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==================================================
# 6. PRINT PREVIEW
# ==================================================

print("\n========== TABLE CHUNKING SUMMARY ==========")

print(f"Total chunks: {len(chunks)}")

for chunk in chunks:

    print(f"\n{chunk['chunk_id']}")

    print(chunk["content"])

    print(
        "Review required:",
        chunk["metadata"]["review_required"]
    )

print(f"\nSaved to: {OUTPUT_PATH}")
