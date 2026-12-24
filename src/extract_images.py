import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

OUTPUT_DIR = Path("data/processed/images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

doc = pymupdf.open(PDF_PATH)

for page_number, page in enumerate(doc, start=1):

    images = page.get_images(full=True)

    for image_number, img in enumerate(images, start=1):

        xref = img[0]
        image_info = doc.extract_image(xref)

        image_bytes = image_info["image"]
        image_ext = image_info["ext"]

        filename = (
            f"page_{page_number}_image_{image_number}.{image_ext}"
        )

        output_path = OUTPUT_DIR / filename

        output_path.write_bytes(image_bytes)

        print("Extracted:", output_path)

doc.close()

print("\nImage extraction completed!")