
import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

doc = pymupdf.open(PDF_PATH)
page = doc[4]

blocks = page.get_text("blocks")

left_column = []
right_column = []

for block in blocks:

    x0, y0, x1, y1 = block[:4]
    text = block[4].strip()

    if not text:
        continue

    # Ignore narrow vertical labels
    if x1 - x0 < 30:
        continue

    # Classify using the horizontal centre
    centre_x = (x0 + x1) / 2

    if centre_x < 300:
        left_column.append(block)

    else:
        right_column.append(block)


# Sort each column from top to bottom
left_column.sort(key=lambda b: b[1])
right_column.sort(key=lambda b: b[1])


print("\n========== LEFT COLUMN ==========")

for block in left_column:
    print(block[4].strip(), "\n")


print("\n========== RIGHT COLUMN ==========")

for block in right_column:
    print(block[4].strip(), "\n")


doc.close()
