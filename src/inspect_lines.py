import pymupdf
from pathlib import Path

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

print("Starting PDF extraction...")

doc = pymupdf.open(PDF_PATH)
print("PDF opened successfully!")
print("Total pages:", len(doc))

page = doc[4]
data = page.get_text("dict")

print("Number of blocks:", len(data["blocks"]))

# for i, block in enumerate(data["blocks"], start=1):
#     if block["type"] == 0:
#         print(f"Block {i}:")
#         print(block.get("lines", [{}])[0].get("spans", [{}])[0].get("text", ""))
# for block_number, block in enumerate(data["blocks"], start=1):
#     if block["type"] != 0:
#         continue

#     block_text = " ".join(
#         span["text"]
#         for line in block["lines"]
#         for span in line["spans"]
#     )

#     if block_number in [5, 17, 18]:
#         print(f"\n========== BLOCK {block_number} ==========")

#         for line in block["lines"]:
#             line_text = "".join(
#                 span["text"] for span in line["spans"]
#             )

#             print("Coordinates:", line["bbox"])
#             print("Text:", line_text)

# for page_number, page in enumerate(doc, start=1):
#     data = page.get_text("dict")

#     text_blocks = [
#         block for block in data["blocks"]
#         if block["type"] == 0
#     ]

#     print(
#         f"Page {page_number}: "
#         f"{len(text_blocks)} text blocks"
#     )
# doc.close()
# page = doc[2]
# data = page.get_text("dict")

# for i, block in enumerate(data["blocks"], start=1):
#     if block["type"] != 0:
#         continue

#     text = " ".join(
#         span["text"]
#         for line in block["lines"]
#         for span in line["spans"]
#     )

#     print(f"\nBLOCK {i}")
#     print("Characters:", len(text))
#     print("Text:", text[:180])

# page = doc[2]

# tables = page.find_tables()

# print("Tables found:", len(tables.tables))

# for i, table in enumerate(tables.tables, start=1):
#     print(f"\nTABLE {i}")
#     print("Rows:", table.row_count)
#     print("Columns:", table.col_count)

#     extracted = table.extract()

#     for row in extracted[:5]:
#         print(row)
# page = doc[2]
# data = page.get_text("dict")

# for block_number, block in enumerate(data["blocks"], start=1):
#     if block["type"] != 0:
#         continue

#     for line in block["lines"]:
#         direction = line.get("dir", (1, 0))

#         if abs(direction[1]) > 0.1:
#             text = "".join(
#                 span["text"] for span in line["spans"]
#             )

#             print(
#                 f"Block {block_number} | "
#                 f"Direction: {direction} | "
#                 f"Text: {text[:100]}"
#             )

# for page_number, page in enumerate(doc, start=1):

#     data = page.get_text("dict")

#     horizontal = 0
#     rotated = 0

#     for block in data["blocks"]:
#         if block["type"] != 0:
#             continue

#         for line in block["lines"]:
#             direction = line.get("dir", (1, 0))

#             if abs(direction[1]) > 0.1:
#                 rotated += 1
#             else:
#                 horizontal += 1

#     print(
#         f"Page {page_number}: "
#         f"Horizontal lines = {horizontal}, "
#         f"Rotated lines = {rotated}"
#     )

# for page_number, page in enumerate(doc, start=1):

#     data = page.get_text("dict")

#     horizontal = 0
#     rotated = 0

#     for block in data["blocks"]:
#         if block["type"] != 0:
#             continue

#         for line in block["lines"]:
#             direction = line.get("dir", (1, 0))

#             if abs(direction[1]) > 0.1:
#                 rotated += 1
#             else:
#                 horizontal += 1

#     if rotated > horizontal:
#         layout = "Predominantly rotated"
#     else:
#         layout = "Predominantly horizontal"

#     print(f"Page {page_number}: {layout}")
# page = doc[2]
# data = page.get_text("dict")

# for block in data["blocks"]:
#     if block["type"] != 0:
#         continue

#     for line in block["lines"]:
#         for span in line["spans"]:
#             print(
#                 "Text:", span["text"],
#                 "| Coordinates:", span["bbox"],
#                 "| Direction:", line["dir"]
#             )

# page = doc[2]
# data = page.get_text("dict")

# spans = []

# for block in data["blocks"]:
#     if block["type"] != 0:
#         continue

#     for line in block["lines"]:
#         for span in line["spans"]:
#             text = span["text"].strip()

#             if not text:
#                 continue

#             x0, y0, x1, y1 = span["bbox"]

#             spans.append({
#                 "text": text,
#                 "x": round((x0 + x1) / 2, 1),
#                 "y": round((y0 + y1) / 2, 1)
#             })

# spans.sort(key=lambda item: item["x"])

# for item in spans[:30]:
#     print(item)


# x_positions = sorted({
#     round(item["x"] / 5) * 5
#     for item in spans
#     if 140 < item["x"] < 420
# })

# print(x_positions)

# x0, y0, x1, y1 = span["bbox"]

# x_centre = (x0 + x1) / 2
# y_centre = (y0 + y1) / 2

# rotated_x = y_centre
# rotated_y = -x_centre

# print(
#     f"{span['text']:<25} "
#     f"rot_x={rotated_x:7.1f} "
#     f"rot_y={rotated_y:7.1f}"
# )

# page = doc[2]
# data = page.get_text("dict")

# for block in data["blocks"]:
#     if block["type"] != 0:
#         continue

#     for line in block["lines"]:
#         for span in line["spans"]:
#             x0, y0, x1, y1 = span["bbox"]

#             x_centre = (x0 + x1) / 2
#             y_centre = (y0 + y1) / 2

#             rotated_x = y_centre
#             rotated_y = -x_centre

#             print(
#                 f"{span['text']:<25} "
#                 f"rot_x={rotated_x:7.1f} "
#                 f"rot_y={rotated_y:7.1f}"
#             )
# print("Finished!")

# text = span["text"].strip()

# if any(
#     keyword.lower() in text.lower()
#     for keyword in [
#         "Dataset",
#         "Reference",
#         "country",
#         "Vendor",
#         "Case set",
#         "Exam type",
#         "Total",
#         "Cancer",
#         "Benign",
#         "Normal",
#     ]
# ):
#     print(
#         f"{text:<30} "
#         f"rot_x={rotated_x:7.1f} "
#         f"rot_y={rotated_y:7.1f}"
#     )

page = doc[2]
data = page.get_text("dict")

spans = []

for block in data["blocks"]:
    if block["type"] != 0:
        continue

    for line in block["lines"]:
        for span in line["spans"]:
            x0, y0, x1, y1 = span["bbox"]

            spans.append({
                "text": span["text"].strip(),
                "rot_x": (y0 + y1) / 2,
                "rot_y": -(x0 + x1) / 2
            })

# Inspect the headers
keywords = ["Dataset", "Reference", "country", "Vendor", "Case set"]

for item in spans:
    if any(k.lower() in item["text"].lower() for k in keywords):
        print(item)


for item in spans:
    if item["text"] in ["A", "Wallis et al., 2012 (", "Sweden, UK", "GE", "129", "40", "23", "66", "14"]:
        print(item)


print('*****************************')
target_y = -172.3
tolerance = 2.0

row_a = [
    item for item in spans
    if abs(item["rot_y"] - target_y) < tolerance
]

row_a.sort(key=lambda item: item["rot_x"], reverse=True)

for item in row_a:
    print(item["text"], " | ", round(item["rot_x"], 1))