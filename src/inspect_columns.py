
import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

doc = pymupdf.open(PDF_PATH)

for page_number, page in enumerate(doc, start=1):

    blocks = page.get_text("blocks")

    print(f"\n========== PAGE {page_number} ==========")
    print("Page width:", page.rect.width)

    for block in blocks:

        x0, y0, x1, y1 = block[:4]
        text = block[4].strip()

        if not text or x1 - x0 < 30:
            continue

        centre_x = (x0 + x1) / 2

        print(
            f"X: {x0:.1f}-{x1:.1f} | "
            f"Centre: {centre_x:.1f} | "
            f"Text: {text[:90]}"
        )

doc.close()
