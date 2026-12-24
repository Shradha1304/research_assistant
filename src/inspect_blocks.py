import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

doc = pymupdf.open(PDF_PATH)

page = doc[4]

blocks = page.get_text("blocks", sort=True)

for i, block in enumerate(blocks):

    x0, y0, x1, y1, text = block[:5]

    print(f"\nBLOCK {i + 1}")
    print("Position:", (x0, y0, x1, y1))
    print("Text:", text[:400].replace("\n", " "))

doc.close()