
import json
import re
from pathlib import Path

import pymupdf

from text_normalizer import normalize_pdf_text


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"

TABLE_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "table_chunks.json"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "unified_chunks.json"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_TEXT_LENGTH = 80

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


def make_paper_id(filename):
    """Create a deterministic, collision-safe slug from a PDF filename."""
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug[:32] or "paper"


# ==================================================
# 2. TEXT CLEANING
# ==================================================

def clean_text(text):
    """Normalize PDF artifacts and whitespace while preserving scientific content."""
    return normalize_pdf_text(text)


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

def _bbox_overlaps_any(block_bbox, exclude_bboxes, threshold=0.35):
    """Return True if a text block overlaps any excluded table bounding box."""
    if not block_bbox or not exclude_bboxes:
        return False
    bx0, by0, bx1, by1 = block_bbox
    b_area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    if b_area <= 0:
        return False
    for tx0, ty0, tx1, ty1 in exclude_bboxes:
        ix0 = max(bx0, tx0)
        iy0 = max(by0, ty0)
        ix1 = min(bx1, tx1)
        iy1 = min(by1, ty1)
        i_area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        if i_area / b_area >= threshold:
            return True
    return False


def extract_page_text(page, page_number, skip_rotated_pages=None, exclude_bboxes=None):
    """
    Extract horizontal text blocks in their original
    extraction order.

    If skip_rotated_pages contains page_number, rotated text
    on that page is skipped (e.g., when a curated table has
    already been reconstructed separately for that paper).
    Blocks overlapping `exclude_bboxes` (accepted table regions)
    are skipped to avoid duplicate prose/table chunks.
    """

    page_data = page.get_text("dict")
    extracted_blocks = []
    skip_rotated = bool(skip_rotated_pages and page_number in skip_rotated_pages)

    for block in page_data["blocks"]:

        if block["type"] != 0:
            continue

        if exclude_bboxes and _bbox_overlaps_any(block.get("bbox"), exclude_bboxes):
            continue

        block_lines = []

        for line in block["lines"]:

            dx, dy = line.get("dir", (1, 0))

            is_horizontal = (
                abs(dx) > 0.99
                and abs(dy) < 0.01
            )

            if skip_rotated and not is_horizontal:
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

def build_text_chunks(
    doc,
    source_file,
    paper_id,
    skip_rotated_pages=None,
    table_bboxes_by_page=None,
):
    """Build uniquely identified text chunks for a single PDF document."""

    text_chunks = []

    for page_index in range(len(doc)):

        page_number = page_index + 1
        page = doc[page_index]

        blocks = extract_page_text(
            page,
            page_number,
            skip_rotated_pages=skip_rotated_pages,
            exclude_bboxes=(table_bboxes_by_page or {}).get(page_number),
        )

        paragraphs = combine_blocks_into_paragraphs(
            blocks
        )

        print(
            f"  Page {page_number}: "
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
                        f"{paper_id}_text_page_{page_number}_"
                        f"paragraph_{paragraph_index}_"
                        f"part_{piece_index}"
                    ),

                    "content": piece,

                    "metadata": {
                        "paper_id": paper_id,
                        "source_file": source_file,
                        "page": page_number,
                        "paragraph": paragraph_index,
                        "content_type": "text",
                        "review_required": False
                    }
                }

                text_chunks.append(chunk)

    return text_chunks


def is_real_data_table(cleaned_rows):
    """
    Filter out false-positive layout/author/affiliation blocks emitted by
    PyMuPDF's find_tables() while preserving real quantitative data tables.
    """
    if not cleaned_rows or len(cleaned_rows) < 2:
        return False

    headers = cleaned_rows[0]
    non_empty_headers = [h for h in headers if h]
    if len(non_empty_headers) < 2:
        return False

    # Reject author/email/DOI header blocks masquerading as table headers
    for h in non_empty_headers:
        if "@" in h or "http://" in h or "https://" in h:
            return False
        if re.search(r"\b(?:received|accepted|published\s+online)\s*:", h, re.IGNORECASE):
            return False

    # Real column headers are compact labels, not full prose sentences
    avg_hdr_len = sum(len(h) for h in non_empty_headers) / len(non_empty_headers)
    if avg_hdr_len > 55:
        return False

    data_rows = cleaned_rows[1:]
    all_cells = [cell for row in data_rows for cell in row]
    non_empty_cells = [c for c in all_cells if c]
    if not non_empty_cells:
        return False

    # Reject excessively sparse grids
    if len(non_empty_cells) / max(len(all_cells), 1) < 0.35:
        return False

    # Reject prose-only multi-column blocks with almost no numeric content
    avg_cell_len = sum(len(c) for c in non_empty_cells) / len(non_empty_cells)
    numeric_cells = sum(1 for c in non_empty_cells if re.search(r"\d", c))
    if avg_cell_len > 85 and (numeric_cells / len(non_empty_cells)) < 0.15:
        return False

    return True


def extract_auto_table_chunks(doc, source_file, paper_id):
    """
    Automatically extract real structured data tables from a PDF using PyMuPDF.
    Returns (table_chunks, table_bboxes_by_page).
    """
    table_chunks = []
    table_bboxes_by_page = {}

    for page_index in range(len(doc)):
        page_number = page_index + 1
        page = doc[page_index]
        if not hasattr(page, "find_tables"):
            continue

        try:
            tables = getattr(page.find_tables(), "tables", [])
        except Exception:
            continue

        for table_index, table in enumerate(tables, start=1):
            try:
                rows = table.extract()
            except Exception:
                continue

            cleaned_rows = [
                [clean_text(str(cell)) if cell is not None else "" for cell in row]
                for row in (rows or [])
            ]
            cleaned_rows = [row for row in cleaned_rows if any(row)]
            if not is_real_data_table(cleaned_rows):
                continue

            bbox = getattr(table, "bbox", None)
            if bbox:
                table_bboxes_by_page.setdefault(page_number, []).append(tuple(bbox))

            headers = cleaned_rows[0]
            for row_index, row in enumerate(cleaned_rows[1:], start=1):
                pairs = []
                fields = {}
                for col_index, value in enumerate(row):
                    if not value:
                        continue
                    col_name = (
                        headers[col_index]
                        if col_index < len(headers) and headers[col_index]
                        else f"Column {col_index + 1}"
                    )
                    pairs.append(f"{col_name}: {value}")
                    fields[col_name] = value

                if not pairs:
                    continue

                metadata = {
                    "paper_id": paper_id,
                    "source_file": source_file,
                    "page": page_number,
                    "table_index": table_index,
                    "content_type": "table_row",
                    "review_required": False,
                }
                for key, val in fields.items():
                    if key.strip().lower() == "dataset" and val.strip():
                        metadata["dataset"] = val.strip()
                        break

                table_chunks.append({
                    "chunk_id": (
                        f"{paper_id}_table_page_{page_number}_"
                        f"t{table_index}_r{row_index}"
                    ),
                    "content": "\n".join(pairs),
                    "metadata": metadata,
                    "fields": fields,
                })

    return table_chunks, table_bboxes_by_page


# ==================================================
# 7. LOAD CURATED TABLE CHUNKS (GROUPED BY PAPER)
# ==================================================

def load_curated_table_chunks():
    """
    Load optional curated table_chunks.json grouped by source_file.

    Returns dict: {source_file: [chunk, ...]}.
    """
    grouped = {}

    if not TABLE_CHUNKS_PATH.exists():
        return grouped

    with open(
        TABLE_CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        table_chunks = json.load(file)

    for chunk in table_chunks:
        metadata = dict(chunk.get("metadata", {}))
        if metadata.get("content_type") != "table_row":
            raise ValueError(
                f"Unexpected chunk type: {chunk.get('chunk_id')}"
            )

        source_file = metadata.get("source_file", "unknown")
        paper_id = make_paper_id(source_file)
        metadata["paper_id"] = paper_id

        orig_id = chunk["chunk_id"]
        prefixed_id = (
            orig_id if orig_id.startswith(f"{paper_id}_")
            else f"{paper_id}_{orig_id}"
        )

        normalized = dict(chunk)
        normalized["chunk_id"] = prefixed_id
        normalized["content"] = "\n".join(
            clean_text(line) for line in chunk["content"].splitlines()
        ).strip()
        normalized["metadata"] = metadata
        grouped.setdefault(source_file, []).append(normalized)

    return grouped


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

    print("\n========== MULTI-PAPER CORPUS QUALITY REPORT ==========")

    papers = {}
    for chunk in chunks:
        source = chunk["metadata"].get("source_file", "Unknown")
        entry = papers.setdefault(source, {"pages": set(), "text": 0, "table": 0})
        if chunk["metadata"].get("page") is not None:
            entry["pages"].add(chunk["metadata"]["page"])
        if chunk["metadata"]["content_type"] == "table_row":
            entry["table"] += 1
        else:
            entry["text"] += 1

    print(f"Total papers: {len(papers)}")
    for source in sorted(papers):
        entry = papers[source]
        total = entry["text"] + entry["table"]
        print(
            f"  - {source}: {len(entry['pages'])} pages | "
            f"{entry['text']} text | {entry['table']} table | {total} total"
        )

    print(f"\nTotal chunks: {len(chunks)}")
    print(f"Text chunks: {len(text_chunks)}")
    print(f"Table chunks: {len(table_chunks)}")

    if text_chunks:
        lengths = [len(chunk["content"]) for chunk in text_chunks]
        print(f"Shortest text chunk: {min(lengths)} characters")
        print(f"Longest text chunk: {max(lengths)} characters")
        print(
            f"Average text chunk length: "
            f"{sum(lengths) / len(lengths):.1f} characters"
        )


# ==================================================
# 10. MAIN MULTI-PAPER PIPELINE
# ==================================================

def process_all_papers(raw_dir=RAW_DIR):
    """Process every PDF in `raw_dir` into one unified multi-paper corpus."""
    pdf_files = sorted(Path(raw_dir).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {raw_dir}")

    curated_tables_by_paper = load_curated_table_chunks()

    unified_chunks = []
    used_paper_ids = set()

    for pdf_path in pdf_files:
        source_file = pdf_path.name
        paper_id = make_paper_id(source_file)

        # Avoid slug collisions if two filenames share the same 32-char prefix
        if paper_id in used_paper_ids:
            suffix = 2
            while f"{paper_id}_{suffix}" in used_paper_ids:
                suffix += 1
            paper_id = f"{paper_id}_{suffix}"
        used_paper_ids.add(paper_id)

        curated_tables = curated_tables_by_paper.get(source_file, [])
        skip_rotated_pages = (
            {c["metadata"]["page"] for c in curated_tables if c["metadata"].get("page") is not None}
            if curated_tables
            else None
        )

        print(f"\nProcessing: {source_file} (paper_id={paper_id})")
        doc = pymupdf.open(pdf_path)
        try:
            if curated_tables:
                table_chunks = curated_tables
                table_bboxes_by_page = {}
                table_mode = "curated"
            else:
                table_chunks, table_bboxes_by_page = extract_auto_table_chunks(
                    doc,
                    source_file=source_file,
                    paper_id=paper_id,
                )
                table_mode = "auto"

            text_chunks = build_text_chunks(
                doc,
                source_file=source_file,
                paper_id=paper_id,
                skip_rotated_pages=skip_rotated_pages,
                table_bboxes_by_page=table_bboxes_by_page,
            )
        finally:
            doc.close()

        print(
            f"  -> {len(text_chunks)} text chunks, "
            f"{len(table_chunks)} table chunks ({table_mode})"
        )
        unified_chunks.extend(build_unified_corpus(text_chunks, table_chunks))

    return unified_chunks


def main():

    print(f"Scanning PDFs in: {RAW_DIR}")
    unified_chunks = process_all_papers(RAW_DIR)

    # Check for duplicate chunk IDs across all papers.
    chunk_ids = [chunk["chunk_id"] for chunk in unified_chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs detected across unified corpus.")

    # Save unified corpus.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(unified_chunks, file, indent=4, ensure_ascii=False)

    print_quality_report(unified_chunks)
    print(f"\nUnified multi-paper corpus saved to: {OUTPUT_PATH}")




if __name__ == "__main__":
    main()
