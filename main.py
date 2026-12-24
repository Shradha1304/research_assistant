
from pathlib import Path
import pymupdf

# Locate the PDF
PDF_PATH = Path("data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf")

# Check whether the PDF exists
if not PDF_PATH.exists():
    raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

# Open the PDF
pdf = pymupdf.open(PDF_PATH)

print("Number of pages:", len(pdf))
print("\nPDF metadata:")
print(pdf.metadata)

# Extract text page by page
pages = []

for page_number, page in enumerate(pdf, start=1):
    text = page.get_text("text", sort=True)

    pages.append({
        "page": page_number,
        "text": text
    })

    print(
        f"Page {page_number}: "
        f"{len(text)} characters extracted"
    )

# Combine extracted text
full_text = "\n\n".join(
    f"PAGE {item['page']}\n{item['text']}"
    for item in pages
)

# Save extracted text
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "raw_extraction.txt"
output_path.write_text(full_text, encoding="utf-8")

print("\nExtraction completed!")
print("Saved to:", output_path)

# Inspect the beginning of the extracted text
print("\nFIRST 2000 CHARACTERS:\n")
print(full_text[:2000])

pdf.close()
