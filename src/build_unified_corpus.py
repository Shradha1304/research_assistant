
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
    Extract horizontal text blocks in their original
    extraction order.

    Rotated text on page 3 is excluded because its
    table has already been reconstructed separately.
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

            # Do not filter short blocks yet.
            # A short block may be part of a larger paragraph.
            if block_text:
                extracted_blocks.append(block_text)

    return extracted_blocks


# ==================================================
# 4. RECONSTRUCT PARAGRAPHS
# ==================================================

def combine_blocks_into_paragraphs(blocks):
    """
    Join PDF blocks that appear to be fragments
    of the same paragraph.

    A block ending without sentence punctuation is
    treated as a possible continuation.
    """

    paragraphs = []
    current_paragraph = ""

    for block in blocks:

        block = clean_text(block)

        if not block:
            continue

        if not current_paragraph:
            current_paragraph = block
            continue

        previous_ends_sentence = bool(
            re.search(r'[.!?]["\')\]]?$', current_paragraph)
        )

        # Join blocks when the previous block appears
        # to end mid-sentence.
        if not previous_ends_sentence:

            # Repair words split by PDF line hyphenation.
            if current_paragraph.endswith("-"):
                current_paragraph = (
                    current_paragraph[:-1] + block
                )
            else:
                current_paragraph += " " + block

        else:
            paragraphs.append(current_paragraph)
            current_paragraph = block

    if current_paragraph:
        paragraphs.append(current_paragraph)

    return [
        paragraph
        for paragraph in paragraphs
        if is_useful_block(paragraph)
    ]


# ==================================================
# 5. SPLIT PARAGRAPHS INTO OVERLAPPING CHUNKS
# ==================================================


def split_into_chunks(text, chunk_size, overlap):
    """
    Create chunks using sentence boundaries.

    Overlap is added using complete sentences rather
    than arbitrary character slices.
    """

    text = clean_text(text)

    if not text:
        return []

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text
    )

    # Split unusually long sentences into smaller pieces.
    atomic_units = []

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        if len(sentence) > chunk_size:

            atomic_units.extend(
                split_long_sentence(
                    sentence,
                    chunk_size,
                    overlap
                )
            )

        else:
            atomic_units.append(sentence)

    chunks = []
    current_units = []
    current_length = 0

    for unit in atomic_units:

        additional_length = (
            len(unit) + 1 if current_units else len(unit)
        )

        if current_length + additional_length <= chunk_size:

            current_units.append(unit)
            current_length += additional_length

        else:

            if current_units:
                chunks.append(" ".join(current_units))

            # Retain complete previous sentences as overlap.
            overlap_units = []
            overlap_length = 0

            for previous_unit in reversed(current_units):

                proposed_length = (
                    overlap_length
                    + len(previous_unit)
                    + (1 if overlap_units else 0)
                )

                if proposed_length > overlap:
                    break

                overlap_units.insert(0, previous_unit)
                overlap_length = proposed_length

            current_units = overlap_units.copy()
            current_length = len(" ".join(current_units))

            # Add the new sentence.
            if current_units:
                current_units.append(unit)
                current_length += len(unit) + 1
            else:
                current_units = [unit]
                current_length = len(unit)

    if current_units:
        chunks.append(" ".join(current_units))

    return chunks


def split_long_sentence(sentence, chunk_size, overlap):
    """
    Fallback for individual sentences exceeding
    the maximum chunk size.
    """

    words = sentence.split()

    chunks = []
    current_words = []

    for word in words:

        candidate = " ".join(current_words + [word])

        if len(candidate) <= chunk_size:
            current_words.append(word)

        else:

            if current_words:
                chunks.append(" ".join(current_words))

            current_words = [word]

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


# ==================================================
# 6. BUILD TEXT CHUNKS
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

        paragraphs = combine_blocks_into_paragraphs(
            blocks
        )

        print(
            f"Page {page_number}: "
            f"{len(blocks)} blocks -> "
            f"{len(paragraphs)} paragraphs"
        )

        for paragraph_index, paragraph in enumerate(paragraphs):

            pieces = split_into_chunks(
                paragraph,
                CHUNK_SIZE,
                CHUNK_OVERLAP
            )

            for piece_index, piece in enumerate(pieces):

                chunk = {
                    "chunk_id": (
                        f"text_page_{page_number}_"
                        f"paragraph_{paragraph_index}_"
                        f"part_{piece_index}"
                    ),

                    "content": piece,

                    "metadata": {
                        "source_file": PDF_PATH.name,
                        "page": page_number,
                        "paragraph": paragraph_index,
                        "content_type": "text",
                        "review_required": False
                    }
                }

                text_chunks.append(chunk)

    return text_chunks

# ==================================================
# 7. LOAD TABLE CHUNKS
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
# 8. COMBINE TEXT AND TABLE CHUNKS
# ==================================================

def build_unified_corpus(text_chunks, table_chunks):

    unified_chunks = []

    unified_chunks.extend(text_chunks)

    unified_chunks.extend(table_chunks)

    return unified_chunks


# ==================================================
# 9. CORPUS QUALITY REPORT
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
# 10. MAIN PIPELINE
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

    print("\n========== CHUNK BOUNDARY CHECK ==========")
    print("\n========== CHUNK BOUNDARY CHECK ==========")

    for chunk in text_chunks[:10]:

        content = chunk["content"]

        print("\nCHUNK:", chunk["chunk_id"])
        print("LENGTH:", len(content))
        print("START:", content[:180])
        print("END:", content[-180:])




if __name__ == "__main__":
    main()
