import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)


# OUTPUT_PATH = Path("data/processed/page_inspection.txt")

# doc = pymupdf.open(PDF_PATH)

# report = []

# report.append(f"TOTAL PAGES: {len(doc)}")

# for i, page in enumerate(doc):
#     text = page.get_text("text", sort=True)

#     report.append(f"\n{'=' * 60}")
#     report.append(f"PAGE {i + 1}")
#     report.append(f"CHARACTERS: {len(text)}")
#     report.append(f"{'=' * 60}")

#     report.append("\nSTART OF PAGE:\n")
#     report.append(text[:1000])

#     report.append("\nEND OF PAGE:\n")
#     report.append(text[-500:])

# OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# OUTPUT_PATH.write_text(
#     "\n".join(report),
#     encoding="utf-8"
# )

# print("Inspection completed!")
# print("Total pages:", len(doc))
# print("Report saved to:", OUTPUT_PATH)

# doc.close()

import pymupdf

doc = pymupdf.open(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

# for i, page in enumerate(doc):
#     text = page.get_text("text", sort=True)

#     print(
#         f"Page {i+1}: "
#         f"{len(text)} characters | "
#         f"{len(text.split())} words | "
#         f"{len(page.get_images(full=True))} images"
#     )

# doc.close()

page = doc[4]

images = page.get_images(full=True)

for i, img in enumerate(images, start=1):
    xref = img[0]
    image_info = doc.extract_image(xref)

    print(f"\nImage {i}")
    print("XREF:", xref)
    print("Width:", image_info["width"])
    print("Height:", image_info["height"])
    print("Format:", image_info["ext"])
    print("Size:", len(image_info["image"]), "bytes")

doc.close()