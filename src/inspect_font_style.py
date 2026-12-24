
import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

doc = pymupdf.open(PDF_PATH)
page = doc[4]

data = page.get_text("dict")

for block_number, block in enumerate(data["blocks"], start=1):

    if block["type"] != 0:
        continue

    print(f"\nBLOCK {block_number}")

    for line in block["lines"]:

        for span in line["spans"]:

            print({
                "text": span["text"][:100],
                "font": span["font"],
                "size": span["size"],
                "flags": span["flags"],
                "bbox": span["bbox"]
            })

doc.close()
