
import json
import re
from pathlib import Path

import pymupdf


# ==================================================
# 1. CONFIGURATION
# ==================================================

PDF_PATH = Path(
    "data/raw/standalone_ai_for_breast_cancer_detection_in_mamography.pdf"
)

TABLE_CHUNKS_PATH = Path(
    "data/processed/table_chunks.json"
)

OUTPUT_PATH = Path(
    "data/processed/unified_chunks.json"
)

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_TEXT_LENGTH = 80

# Page 3 contains the rotated table.
TABLE_PAGE = 3

# Common standalone PDF labels that are not useful evidence.
IGNORED_LABELS = {
    "article",
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "references",
    "supplementary material",
}


# ==================================================
# 2. TEXT CLEANING
# ==================================================

def clean_text(text):
    """Normalize whitespace while preserving scientific content."""

    text = text.replace("\x00", "")

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def is_useful_block(text):
    """Filter out short labels and non-informative fragments."""

    text = clean_text(text)

    if len(text) < MIN_TEXT_LENGTH:
        return False

    if text.lower().strip(" .:-") in IGNORED_LABELS:
        return False

    # Skip blocks containing only page numbers.
    if re.fullmatch(r"\d+", text):
        return False

    return True


# ==================================================
# 3. EXTRACT NORMAL TEXT FROM PDF
# ==================================================

def extract_page_text(page, page_number):
    """
    Extract horizontal text blocks.

    Exclude rotated text from page 3 because that page
    contains the separately reconstructed table.
    """

    page_data = page.get_text("dict")

    extracted_blocks = []

    for block in page_data["blocks"]:

        if block["type"] != 0:
            continue

        block_lines = []

        for line in block["lines"]:

            dx, dy = line.get("dir", (1, 0))

            is_horizontal = (
                abs(dx) > 0.99
                and abs(dy) < 0.01
            )

            if page_number == TABLE_PAGE and not is_horizontal:
                continue

            line_text = "".join(
                span["text"]
                for span in line["spans"]
            ).strip()

            if line_text:
                block_lines.append(line_text)

        if block_lines:

            block_text = " ".join(block_lines)

            block_text = clean_text(block_text)

            if is_useful_block(block_text):
                extracted_blocks.append(block_text)

    return extracted_blocks


# ==================================================
# 4. SPLIT TEXT INTO OVERLAPPING CHUNKS
# ==================================================

def split_into_chunks(text, chunk_size, overlap):
    """
    Split text into chunks.

    Prefer sentence boundaries, then word boundaries.
    Maintain overlap between consecutive chunks.
    """

    text = clean_text(text)

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks = []

    start = 0

    while start < len(text):

        end = min(
            start + chunk_size,
            len(text)
        )

        if end < len(text):

            # Prefer a sentence boundary.
            sentence_end = text.rfind(
                ". ",
                start,
                end
            )

            if sentence_end > start + chunk_size * 0.5:

                end = sentence_end + 1

            else:

                # Otherwise use a word boundary.
                word_end = text.rfind(
                    " ",
                    start,
                    end
                )

                if word_end > start:
                    end = word_end

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(
            end - overlap,
            start + 1
        )

    return chunks


# ==================================================
# 5. BUILD TEXT CHUNKS
# ==================================================

def build_text_chunks(doc):

    text_chunks = []

    for page_index in range(len(doc)):

        page_number = page_index + 1

        page = doc[page_index]

        blocks = extract_page_text(
            page,
            page_number
        )

        print(
            f"Page {page_number}: "
            f"{len(blocks)} useful text blocks"
        )

        for block_index, block_text in enumerate(blocks):

            pieces = split_into_chunks(
                block_text,
                CHUNK_SIZE,
                CHUNK_OVERLAP
            )

            for piece_index, piece in enumerate(pieces):

                chunk = {
                    "chunk_id": (
                        f"text_page_{page_number}_"
                        f"block_{block_index}_"
                        f"part_{piece_index}"
                    ),

                    "content": piece,

                    "metadata": {
                        "source_file": PDF_PATH.name,
                        "page": page_number,
                        "block": block_index,
                        "content_type": "text",
                        "review_required": False
                    }
                }

                text_chunks.append(chunk)

    return text_chunks


# ==================================================
# 6. LOAD TABLE CHUNKS
# ==================================================

def load_table_chunks():

    if not TABLE_CHUNKS_PATH.exists():

        raise FileNotFoundError(
            f"Table chunks not found: {TABLE_CHUNKS_PATH}"
        )

    with open(
        TABLE_CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        table_chunks = json.load(file)

    for chunk in table_chunks:

        if chunk["metadata"]["content_type"] != "table_row":

            raise ValueError(
                f"Unexpected chunk type: {chunk['chunk_id']}"
            )

    return table_chunks


# ==================================================
# 7. COMBINE TEXT AND TABLE CHUNKS
# ==================================================

def build_unified_corpus(text_chunks, table_chunks):

    unified_chunks = []

    unified_chunks.extend(text_chunks)

    unified_chunks.extend(table_chunks)

    return unified_chunks


# ==================================================
# 8. CORPUS QUALITY REPORT
# ==================================================

def print_quality_report(chunks):

    text_chunks = [
        chunk for chunk in chunks
        if chunk["metadata"]["content_type"] == "text"
    ]

    table_chunks = [
        chunk for chunk in chunks
        if chunk["metadata"]["content_type"] == "table_row"
    ]

    print("\n========== CORPUS QUALITY REPORT ==========")

    print(f"Total chunks: {len(chunks)}")
    print(f"Text chunks: {len(text_chunks)}")
    print(f"Table chunks: {len(table_chunks)}")

    if text_chunks:

        lengths = [
            len(chunk["content"])
            for chunk in text_chunks
        ]

        print(f"Shortest text chunk: {min(lengths)} characters")
        print(f"Longest text chunk: {max(lengths)} characters")
        print(
            f"Average text chunk length: "
            f"{sum(lengths) / len(lengths):.1f} characters"
        )

    print("\n========== SAMPLE TEXT CHUNKS ==========")

    for chunk in text_chunks[:5]:

        print("\nChunk ID:", chunk["chunk_id"])

        print("Page:", chunk["metadata"]["page"])

        print("Length:", len(chunk["content"]))

        print("Preview:", chunk["content"][:250])

    print("\n========== SAMPLE TABLE CHUNK ==========")

    if table_chunks:

        print(
            json.dumps(
                table_chunks[0],
                indent=4,
                ensure_ascii=False
            )
        )


# ==================================================
# 9. MAIN PIPELINE
# ==================================================

def main():

    print("Opening PDF...")

    if not PDF_PATH.exists():

        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}"
        )

    doc = pymupdf.open(PDF_PATH)

    print("\nBuilding text chunks...")

    text_chunks = build_text_chunks(doc)

    print(
        f"\nText chunks created: {len(text_chunks)}"
    )

    doc.close()

    print("\nLoading table chunks...")

    table_chunks = load_table_chunks()

    print(
        f"Table chunks loaded: {len(table_chunks)}"
    )

    print("\nCombining text and table chunks...")

    unified_chunks = build_unified_corpus(
        text_chunks,
        table_chunks
    )

    # Check for duplicate chunk IDs.
    chunk_ids = [
        chunk["chunk_id"]
        for chunk in unified_chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):

        raise ValueError(
            "Duplicate chunk IDs detected."
        )

    # Save unified corpus.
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
            unified_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print_quality_report(unified_chunks)

    print(
        f"\nUnified corpus saved to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
