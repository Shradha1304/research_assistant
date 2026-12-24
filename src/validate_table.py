
import json
from pathlib import Path
from copy import deepcopy


# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT_PATH = Path(
    "data/processed/page_3_table.json"
)

OUTPUT_PATH = Path(
    "data/processed/validated_table.json"
)


# ==================================================
# 2. MANUAL VALIDATION REGISTRY
# ==================================================

# Only add a correction here after checking the original PDF.
# Format:
#
# "Dataset": {
#     "Column name": "Corrected value"
# }

MANUAL_CORRECTIONS = {
    # Example:
    # "A": {
    #     "Case set population": "verified corrected value"
    # }
}


# Cells that still need visual comparison with the PDF.
REVIEW_REQUIRED = {
    "A": {
        "Case set population",
        "Exam type"
    },
    "B": {
        "Case set population"
    },
    "C": {
        "Exam type"
    },
    "F": {
        "Vendor"
    },
    "G": {
        "Vendor"
    },
    "H": {
        "Vendor"
    }
}


REVIEW_NOTES = {
    "A": {
        "Case set population": (
            "Check placement of the BI-RADS density condition."
        ),
        "Exam type": (
            "Check whether the BI-RADS density condition "
            "belongs in this cell."
        )
    },
    "B": {
        "Case set population": (
            "Verify the separator between patient age "
            "and screening information."
        )
    },
    "C": {
        "Exam type": (
            "Verify the ordering of priors and the plus symbol."
        )
    },
    "F": {
        "Vendor": (
            "Verify the trailing plus symbol against the PDF."
        )
    },
    "G": {
        "Vendor": (
            "Verify the trailing plus symbol against the PDF."
        )
    },
    "H": {
        "Vendor": (
            "Verify the trailing plus symbol against the PDF."
        )
    }
}


# These numerical columns have already been cross-checked
# against the extracted table totals and dataset counts.

CROSS_CHECKED_COLUMNS = {
    "Total exams",
    "Cancer",
    "Benign lesions",
    "Normal",
    "Radiologists"
}


# ==================================================
# 3. LOAD RECONSTRUCTED TABLE
# ==================================================

print("Loading reconstructed table...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_PATH}"
    )

with open(INPUT_PATH, "r", encoding="utf-8") as file:
    raw_data = json.load(file)


# ==================================================
# 4. BUILD VALIDATED RECORDS
# ==================================================

validated_records = []
correction_log = []

for row in raw_data["rows"]:

    dataset = row["dataset"]

    validated_cells = {}

    for column, cell in row["cells"].items():

        original_value = cell["text"].strip()

        final_value = original_value

        status = "extracted_pending_review"

        note = None

        # Apply an explicitly approved manual correction.
        if (
            dataset in MANUAL_CORRECTIONS
            and column in MANUAL_CORRECTIONS[dataset]
        ):

            final_value = MANUAL_CORRECTIONS[dataset][column]

            status = "manually_corrected"

            correction_log.append({
                "dataset": dataset,
                "column": column,
                "original_value": original_value,
                "corrected_value": final_value
            })

        # Mark previously cross-checked numerical fields.
        elif column in CROSS_CHECKED_COLUMNS:

            status = "cross_checked"

        # Flag uncertain cells.
        if (
            dataset in REVIEW_REQUIRED
            and column in REVIEW_REQUIRED[dataset]
        ):

            if status != "manually_corrected":
                status = "needs_review"

            note = REVIEW_NOTES.get(
                dataset, {}
            ).get(column)

        validated_cells[column] = {
            "value": final_value,
            "raw_extracted_value": original_value,
            "validation_status": status,
            "review_note": note
        }

    validated_records.append({
        "dataset": dataset,

        "source": {
            "file": raw_data["source_file"],
            "page": raw_data["page"],
            "table_title": raw_data["table_title"]
        },

        "row_coordinates": {
            "band_start": row["band_start"],
            "band_end": row["band_end"]
        },

        "cells": validated_cells
    })


# ==================================================
# 5. BUILD FINAL OUTPUT
# ==================================================

validated_data = {
    "document": {
        "source_file": raw_data["source_file"],
        "page": raw_data["page"],
        "table_title": raw_data["table_title"]
    },

    "validation_metadata": {
        "validation_method": (
            "Rule-based validation with explicit manual corrections"
        ),

        "manual_corrections": correction_log,

        "review_required": {
            dataset: sorted(columns)
            for dataset, columns in REVIEW_REQUIRED.items()
        },

        "cross_checked_columns": sorted(
            CROSS_CHECKED_COLUMNS
        )
    },

    "records": validated_records
}


# ==================================================
# 6. SAVE VALIDATED JSON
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
        validated_data,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==================================================
# 7. PRINT VALIDATION SUMMARY
# ==================================================

total_cells = 0
review_cells = 0
cross_checked_cells = 0

print("\n========== VALIDATION SUMMARY ==========")

for record in validated_records:

    print(f"\nDataset {record['dataset']}")

    for column, cell in record["cells"].items():

        if not cell["value"]:
            continue

        total_cells += 1

        status = cell["validation_status"]

        if status == "needs_review":
            review_cells += 1

        elif status == "cross_checked":
            cross_checked_cells += 1

        if status == "needs_review":

            print(
                f"  REVIEW: {column} = {cell['value']}"
            )


print("\n========== FINAL COUNTS ==========")

print(f"Total cells: {total_cells}")
print(f"Cross-checked cells: {cross_checked_cells}")
print(f"Cells needing review: {review_cells}")
print(f"Manual corrections: {len(correction_log)}")

print(f"\nSaved to: {OUTPUT_PATH}")
