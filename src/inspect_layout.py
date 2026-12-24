
import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

doc = pymupdf.open(PDF_PATH)

page = doc[4]
blocks = page.get_text("blocks")

print("Page width:", page.rect.width)
print("Page height:", page.rect.height)

print("\nTEXT BLOCK POSITIONS\n")

for i, block in enumerate(blocks):

    x0, y0, x1, y1 = block[:4]
    text = block[4].strip()

    if not text:
        continue

    # Ignore very small vertical labels for this experiment
    if x1 - x0 < 30:
        continue

    print(f"\nBLOCK {i + 1}")
    print(f"X position: {x0:.1f} to {x1:.1f}")
    print(f"Y position: {y0:.1f} to {y1:.1f}")
    print("Text:", text[:180])

doc.close()
