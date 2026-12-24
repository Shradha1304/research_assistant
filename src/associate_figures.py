import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

doc = pymupdf.open(PDF_PATH)

page_number = 5
page = doc[page_number - 1]

data = page.get_text("dict")
blocks = data["blocks"]

images = []
texts = []

for block in blocks:

    if block["type"] == 1:
        images.append(block)

    elif block["type"] == 0:

        text = ""

        for line in block["lines"]:
            for span in line["spans"]:
                text += span["text"] + " "

        texts.append({
            "text": text.strip(),
            "bbox": block["bbox"]
        })
images.sort(key=lambda image: image["bbox"][1])
for image_number, image in enumerate(images, start=1):

    ix0, iy0, ix1, iy1 = image["bbox"]

    caption_parts = []

    for text_block in texts:

        tx0, ty0, tx1, ty1 = text_block["bbox"]

        horizontal_overlap = (
            min(ix1, tx1) - max(ix0, tx0)
        )

        directly_below = (
            ty0 >= iy1 and ty0 - iy1 < 40
        )

        if horizontal_overlap > 0 and directly_below:
            caption_parts.append(text_block["text"])

    print(f"\nIMAGE {image_number}")
    print("Position:", image["bbox"])
    print("Caption:", " ".join(caption_parts))

doc.close()