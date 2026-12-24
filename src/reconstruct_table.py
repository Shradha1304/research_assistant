
import json
import re
from pathlib import Path
from collections import defaultdict

import pymupdf


# ==================================================
# 1. CONFIGURATION
# ==================================================

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

OUTPUT_PATH = Path(
    "data/processed/page_3_table.json"
)

PAGE_NUMBER = 3

ROW_EDGE_TOLERANCE = 2.5
TABLE_BODY_END = 435.0


# Column boundaries in transformed coordinates.

COLUMNS = {
    "Dataset": (684, 740),
    "Reference": (620, 684),
    "Reading country": (562, 620),
    "Vendor": (505, 562),
    "Case set population": (439, 505),
    "Exam type": (385, 439),
    "Total exams": (344, 385),
    "Cancer": (299, 344),
    "Benign lesions": (248, 299),
    "Normal": (198, 248),
    "Radiologists": (148, 198),
    "Experience": (98, 148),
    "Score scale": (40, 98),
}


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def is_rotated(direction):
    """Identify text lines rotated in the table direction."""

    dx, dy = direction

    return (
        abs(dx) < 0.01
        and abs(dy + 1) < 0.01
    )


def clean_text(text):
    """Strip whitespace from extracted text."""

    return text.strip()


def normalize_symbols(text):
    """Correct known PDF character-encoding substitutions."""

    return (
        text.replace("¼", "=")
            .replace("þ", "+")
            .strip()
    )


def find_column(rotated_x):
    """Assign a text fragment to its column."""

    for column, (low, high) in COLUMNS.items():

        if low <= rotated_x < high:
            return column

    return "Unassigned"


def reconstruct_cell(fragments):
    """
    Reconstruct a cell by grouping fragments into visual lines.
    Retain original fragment information for traceability.
    """

    line_groups = defaultdict(list)

    for item in fragments:

        line_key = round(-item["rotated_y"], 1)

        line_groups[line_key].append(item)

    cell_lines = []

    for line_key in sorted(line_groups):

        line_fragments = sorted(
            line_groups[line_key],
            key=lambda item: item["rotated_x"],
            reverse=True
        )

        line_text = " ".join(
            item["clean_text"]
            for item in line_fragments
        ).strip()

        if line_text:

            cell_lines.append({
                "band": line_key,
                "text": line_text
            })

    return {
        "text": " ".join(
            line["text"] for line in cell_lines
        ),
        "lines": cell_lines,
        "fragments": fragments
    }


def tidy_reference(text):
    """Clean spaces around reference punctuation."""

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)

    return text.strip()


def repair_reference_country(cells):
    """
    Move citation fragments accidentally assigned to
    Reading country back into Reference.
    """

    reference = cells["Reference"]["text"]
    country = cells["Reading country"]["text"]

    match = re.match(
        r"^(\d+\s*\)|\)\s*)(.*)$",
        country
    )

    if match:

        citation_fragment = match.group(1).strip()
        country_remainder = match.group(2).strip()

        reference = (
            reference.rstrip() + " " + citation_fragment
        )

        cells["Reference"]["text"] = tidy_reference(reference)
        cells["Reading country"]["text"] = country_remainder

    else:

        cells["Reference"]["text"] = tidy_reference(reference)


def repair_population_vendor(cells):
    """
    Move a misplaced greater-than sign from Vendor
    to Case set population when it represents an age condition.
    """

    vendor = cells["Vendor"]["text"].strip()
    population = cells["Case set population"]["text"].strip()

    if vendor.startswith(">") and re.match(r"^40\b", population):

        cells["Vendor"]["text"] = vendor.lstrip(">").strip()

        cells["Case set population"]["text"] = (
            ">" + population
        )


def apply_cell_corrections(cells):
    """Apply document-specific corrections to reconstructed cells."""

    # Normalize known character substitutions.
    for column, cell in cells.items():

        cell["text"] = normalize_symbols(cell["text"])

        for line in cell["lines"]:
            line["text"] = normalize_symbols(line["text"])

    # Repair citation fragments crossing column boundaries.
    repair_reference_country(cells)

    # Repair misplaced age-condition symbol.
    repair_population_vendor(cells)


# ==================================================
# 3. OPEN PDF AND EXTRACT ROTATED TEXT SPANS
# ==================================================

print("Opening PDF...")

if not PDF_PATH.exists():
    raise FileNotFoundError(
        f"PDF not found: {PDF_PATH}"
    )

doc = pymupdf.open(PDF_PATH)

if len(doc) < PAGE_NUMBER:
    raise ValueError(
        f"PDF contains only {len(doc)} pages."
    )

page = doc[PAGE_NUMBER - 1]
page_data = page.get_text("dict")

spans = []

for block in page_data["blocks"]:

    if block["type"] != 0:
        continue

    for line in block["lines"]:

        direction = line.get("dir", (1, 0))

        if not is_rotated(direction):
            continue

        for span in line["spans"]:

            text = clean_text(span["text"])

            if not text:
                continue

            x0, y0, x1, y1 = span["bbox"]

            x_centre = (x0 + x1) / 2
            y_centre = (y0 + y1) / 2

            spans.append({
                "text": text,
                "clean_text": text,

                "rotated_x": y_centre,
                "rotated_y": -x_centre,

                "bbox": [
                    round(x0, 2),
                    round(y0, 2),
                    round(x1, 2),
                    round(y1, 2)
                ],

                "font": span["font"],
                "font_size": round(span["size"], 2)
            })


print(f"Extracted {len(spans)} rotated text spans.")


# ==================================================
# 4. IDENTIFY DATASET ANCHORS
# ==================================================

dataset_pattern = re.compile(
    r"^(A|B|C|D|E1|E2|F|G|H|Total)$"
)

anchors = []

for span in spans:

    if dataset_pattern.fullmatch(span["text"]):

        anchors.append({
            "dataset": span["text"],
            "band_x": -span["rotated_y"]
        })


anchors.sort(
    key=lambda item: item["band_x"]
)

print("\nDataset anchors:")

for anchor in anchors:

    print(
        f"{anchor['dataset']:<5} "
        f"{anchor['band_x']:.1f}"
    )


# ==================================================
# 5. RECONSTRUCT DATASET ROWS
# ==================================================

rows = []

for index, anchor in enumerate(anchors):

    start_x = (
        anchor["band_x"] - ROW_EDGE_TOLERANCE
    )

    if index + 1 < len(anchors):

        end_x = (
            anchors[index + 1]["band_x"]
            - ROW_EDGE_TOLERANCE
        )

    else:

        end_x = TABLE_BODY_END

    end_x = min(
        end_x,
        TABLE_BODY_END
    )

    row_spans = [
        span for span in spans
        if start_x <= -span["rotated_y"] < end_x
    ]

    # Create groups for each column.
    column_groups = {
        column: []
        for column in COLUMNS
    }

    column_groups["Unassigned"] = []

    for span in row_spans:

        column = find_column(
            span["rotated_x"]
        )

        column_groups[column].append(span)

    # Reconstruct individual cells.
    reconstructed_cells = {}

    for column, fragments in column_groups.items():

        fragments.sort(
            key=lambda item: (
                -item["rotated_y"],
                -item["rotated_x"]
            )
        )

        reconstructed_cells[column] = reconstruct_cell(
            fragments
        )

    # Apply corrections after cell reconstruction.
    apply_cell_corrections(reconstructed_cells)

    rows.append({
        "dataset": anchor["dataset"],
        "band_start": round(start_x, 2),
        "band_end": round(end_x, 2),
        "cells": reconstructed_cells
    })


# ==================================================
# 6. SEPARATE HEADER AND FOOTNOTES
# ==================================================

first_dataset_x = anchors[0]["band_x"]

header_spans = [
    span for span in spans
    if -span["rotated_y"] <
    first_dataset_x - ROW_EDGE_TOLERANCE
]

footnote_spans = [
    span for span in spans
    if -span["rotated_y"] >= TABLE_BODY_END
]


# ==================================================
# 7. BUILD STRUCTURED JSON
# ==================================================

result = {
    "source_file": PDF_PATH.name,

    "page": PAGE_NUMBER,

    "table_title": (
        "Details of each dataset collected for this study"
    ),

    "header_spans": header_spans,

    "rows": rows,

    "footnote_spans": footnote_spans,

    "metadata": {
        "extraction_method": (
            "PyMuPDF rotated-span and column reconstruction"
        ),

        "coordinate_transform": {
            "rotated_x": "original y centre",
            "rotated_y": "negative original x centre"
        },

        "row_edge_tolerance": ROW_EDGE_TOLERANCE,

        "table_body_end": TABLE_BODY_END,

        "column_boundaries": COLUMNS,

        "symbol_normalization": {
            "¼": "=",
            "þ": "+"
        }
    }
}


# ==================================================
# 8. SAVE JSON
# ==================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        result,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==================================================
# 9. PRINT RECONSTRUCTED TABLE
# ==================================================

print("\n========== RECONSTRUCTED TABLE ==========")

for row in rows:

    print(
        f"\n--- DATASET {row['dataset']} ---"
    )

    for column, cell in row["cells"].items():

        if cell["text"]:

            print(
                f"{column:<22}: {cell['text']}"
            )


# ==================================================
# 10. EXTRACTION SUMMARY
# ==================================================

print("\n========== EXTRACTION SUMMARY ==========")

print(f"Dataset rows: {len(rows)}")

print(
    f"Header fragments: {len(header_spans)}"
)

print(
    f"Footnote fragments: {len(footnote_spans)}"
)

print(
    f"Output saved to: {OUTPUT_PATH}"
)

doc.close()
