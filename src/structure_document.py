
import pymupdf
import json
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

OUTPUT_PATH = Path(
    "data/processed/page_5_structured.json"
)

IMAGE_DIR = Path("data/processed/images")

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

doc = pymupdf.open(PDF_PATH)

page_number = 5
page = doc[page_number - 1]

blocks = page.get_text("dict")["blocks"]

text_blocks = []
image_blocks = []

# Step 1: Separate text blocks and image blocks
for block in blocks:

    if block["type"] == 1:
        image_blocks.append(block)

    elif block["type"] == 0:

        text = ""

        for line in block["lines"]:
            for span in line["spans"]:
                text += span["text"] + " "

        text = text.strip()

        if not text:
            continue

        text_blocks.append({
            "text": text,
            "bbox": block["bbox"]
        })


# Step 2: Sort figures from top to bottom
image_blocks.sort(key=lambda image: image["bbox"][1])

records = []
used_caption_blocks = set()

# Step 3: Associate each figure with its caption
for figure_number, image in enumerate(image_blocks, start=1):

    ix0, iy0, ix1, iy1 = image["bbox"]

    caption_parts = []
    matched_indices = []

    for index, text_block in enumerate(text_blocks):

        tx0, ty0, tx1, ty1 = text_block["bbox"]

        horizontal_overlap = min(ix1, tx1) - max(ix0, tx0)

        vertical_gap = ty0 - iy1

        if (
            horizontal_overlap > 0
            and 0 <= vertical_gap < 40
        ):
            caption_parts.append(text_block["text"])
            matched_indices.append(index)

    caption = " ".join(caption_parts)

    used_caption_blocks.update(matched_indices)

    # Save the actual image
    extension = image.get("ext", "png")

    image_filename = f"page_{page_number}_figure_{figure_number}.{extension}"

    image_path = IMAGE_DIR / image_filename

    image_path.write_bytes(image["image"])

    record = {
        "element_id": f"page_{page_number}_figure_{figure_number:03d}",
        "type": "figure",
        "page": page_number,
        "figure_number": figure_number,
        "caption": caption,
        "image_path": str(image_path),
        "bbox": list(image["bbox"]),
        "source": PDF_PATH.name
    }

    records.append(record)


# Step 4: Add ordinary text blocks
for index, text_block in enumerate(text_blocks, start=1):

    if index - 1 in used_caption_blocks:
        continue

    x0, y0, x1, y1 = text_block["bbox"]

    if y0 < 50 or x1 - x0 < 30:
        continue

    centre_x = (x0 + x1) / 2

    column = "left" if centre_x < 300 else "right"

    record = {
        "element_id": f"page_{page_number}_text_{index:03d}",
        "type": "text_block",
        "page": page_number,
        "column": column,
        "text": text_block["text"],
        "bbox": list(text_block["bbox"]),
        "source": PDF_PATH.name
    }

    records.append(record)


# Step 5: Save structured records
with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(records, file, indent=4, ensure_ascii=False)

print(f"Created {len(records)} records.")

print("\nFigure records:")

for record in records:
    if record["type"] == "figure":
        print(f"\nFigure {record['figure_number']}")
        print("Caption:", record["caption"])
        print("Image:", record["image_path"])

print(f"\nSaved JSON to: {OUTPUT_PATH}")

doc.close()
