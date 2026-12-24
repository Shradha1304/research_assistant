
import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

doc = pymupdf.open(PDF_PATH)

page = doc[4]

blocks = page.get_text("blocks")

text_blocks = []

for block in blocks:

    x0, y0, x1, y1 = block[:4]
    text = block[4].strip()

    if not text:
        continue

    if y0 < 50 or x1 - x0 < 30:
        continue

    centre_x = (x0 + x1) / 2

    column = "left" if centre_x < 300 else "right"

    text_blocks.append({
        "text": text,
        "bbox": (x0, y0, x1, y1),
        "column": column
    })


# Sort separately inside each column
for column in ["left", "right"]:

    column_blocks = [
        block for block in text_blocks
        if block["column"] == column
    ]

    column_blocks.sort(key=lambda b: b["bbox"][1])

    print(f"\n========== {column.upper()} COLUMN ==========")

    for i in range(len(column_blocks) - 1):

        current = column_blocks[i]
        following = column_blocks[i + 1]

        current_bottom = current["bbox"][3]
        next_top = following["bbox"][1]

        vertical_gap = next_top - current_bottom

        print(f"\nPAIR {i + 1}")
        print("Current:", current["text"][:120])
        print("Next:", following["text"][:120])
        print(f"Vertical gap: {vertical_gap:.2f} points")


doc.close()
