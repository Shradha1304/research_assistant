
import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

# doc = pymupdf.open(PDF_PATH)

# total_characters = 0

# print("TOTAL PAGES:", len(doc))

# for i in range(len(doc)):

#     page = doc[i]

#     text = page.get_text("text", sort=True)

#     characters = len(text)
#     words = len(text.split())

#     total_characters += characters

#     print(f"\nPAGE {i + 1}")
#     print("Characters:", characters)
#     print("Words:", words)
#     print("Images:", len(page.get_images(full=True)))
#     print("Text blocks:", len(page.get_text("blocks")))

#     if characters == 0:
#         print("WARNING: NO TEXT EXTRACTED")

# print("\nTOTAL EXTRACTED CHARACTERS:", total_characters)

# doc.close()
doc = pymupdf.open(PDF_PATH)

for i, page in enumerate(doc):
    text = page.get_text("text", sort=True)

    print(f"\n{'=' * 60}")
    print(f"PAGE {i + 1}")
    print(f"{'=' * 60}")

    for line in text.splitlines():
        line = line.strip()

        if line and (
            line.isupper()
            or line.startswith(("Abstract", "Methods", "Results",
                                "Discussion", "Conclusion"))
        ):
            print(line)

doc.close()