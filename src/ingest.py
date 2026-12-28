"""
Reusable PDF ingestion, chunking, and FAISS vector index builder.

Supports uploading any research paper PDF, extracting text and tables across
all pages, building sentence-boundary overlapping chunks, appending/replacing
papers in the shared FAISS index, and removing papers cleanly.
"""

from collections import defaultdict
import json
import re
from pathlib import Path

import faiss
import numpy as np
import pymupdf

from build_unified_corpus import (
    clean_text,
    combine_blocks_into_paragraphs,
    is_real_data_table,
    split_into_chunks,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INDEX_DIR = PROJECT_ROOT / "data" / "index"

CORPUS_PATH = PROCESSED_DIR / "unified_chunks.json"
INDEX_PATH = INDEX_DIR / "research.faiss"
METADATA_PATH = INDEX_DIR / "research_metadata.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_BATCH_SIZE = 32


def make_paper_slug(filename: str) -> str:
    """Create a short, safe identifier prefix from a PDF filename."""
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug[:32] or "paper"


def _extract_tables_from_page(page, page_number: int, source_file: str, slug: str):
    """Extract structured tables on a page as table_row chunks using PyMuPDF."""
    if not hasattr(page, "find_tables"):
        return [], []

    table_chunks = []
    table_bboxes = []

    try:
        finder = page.find_tables()
        tables = getattr(finder, "tables", [])
    except Exception:
        return [], []

    for table_index, table in enumerate(tables, start=1):
        try:
            rows = table.extract()
        except Exception:
            continue

        if not rows or len(rows) < 2:
            continue

        # Clean cell text
        cleaned_rows = [
            [clean_text(str(cell)) if cell is not None else "" for cell in row]
            for row in rows
        ]
        # Drop completely empty rows and filter out fake layout tables
        cleaned_rows = [row for row in cleaned_rows if any(row)]
        if not is_real_data_table(cleaned_rows):
            continue

        headers = cleaned_rows[0]
        # Keep only tables with meaningful headers/cells
        if not any(headers):
            continue

        table_bboxes.append(table.bbox)

        for row_index, row in enumerate(cleaned_rows[1:], start=1):
            pairs = []
            fields = {}
            for col_index, value in enumerate(row):
                if not value:
                    continue
                col_name = headers[col_index] if col_index < len(headers) and headers[col_index] else f"Column {col_index + 1}"
                pairs.append(f"{col_name}: {value}")
                fields[col_name] = value

            if not pairs:
                continue

            content = "\n".join(pairs)
            metadata = {
                "source_file": source_file,
                "page": page_number,
                "table_index": table_index,
                "content_type": "table_row",
                "review_required": False,
            }

            # Detect dataset identifier column if present (keeps dataset-aware lookup working)
            for key, val in fields.items():
                if key.strip().lower() == "dataset" and val.strip():
                    metadata["dataset"] = val.strip()
                    break

            table_chunks.append({
                "chunk_id": f"{slug}_p{page_number}_t{table_index}_r{row_index}",
                "content": content,
                "metadata": metadata,
                "fields": fields,
            })

    return table_chunks, table_bboxes


def _bbox_overlaps_any(bbox, target_bboxes, pad=2.0) -> bool:
    """Return True if bbox substantially overlaps any table bbox."""
    x0, y0, x1, y1 = bbox
    for tx0, ty0, tx1, ty1 in target_bboxes:
        ox0 = max(x0, tx0 - pad)
        oy0 = max(y0, ty0 - pad)
        ox1 = min(x1, tx1 + pad)
        oy1 = min(y1, ty1 + pad)
        if ox1 > ox0 and oy1 > oy0:
            block_area = max((x1 - x0) * (y1 - y0), 1e-6)
            overlap_area = (ox1 - ox0) * (oy1 - oy0)
            if overlap_area / block_area > 0.5:
                return True
    return False


def _extract_page_text_blocks(page, exclude_bboxes=None):
    """Extract horizontal text blocks while optionally skipping table regions."""
    exclude_bboxes = exclude_bboxes or []
    page_data = page.get_text("dict")
    extracted_blocks = []

    for block in page_data.get("blocks", []):
        if block.get("type") != 0:
            continue

        if exclude_bboxes and _bbox_overlaps_any(block["bbox"], exclude_bboxes):
            continue

        block_lines = []
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1, 0))
            if abs(dx) <= 0.99 or abs(dy) >= 0.01:
                continue

            line_text = "".join(
                span.get("text", "") for span in line.get("spans", [])
            ).strip()
            if line_text:
                block_lines.append(line_text)

        if block_lines:
            block_text = clean_text(" ".join(block_lines))
            if block_text:
                extracted_blocks.append(block_text)

    return extracted_blocks


def extract_chunks_from_pdf(
    pdf_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    extract_tables: bool = True,
    on_progress=None,
):
    """
    Extract text and optional table_row chunks from any PDF file.

    Returns (chunks, stats_dict).
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    source_file = pdf_path.name
    slug = make_paper_slug(source_file)

    all_chunks = []
    text_count = 0
    table_count = 0

    doc = pymupdf.open(pdf_path)
    try:
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError(f"PDF has no pages: {source_file}")

        for page_index in range(total_pages):
            page_number = page_index + 1
            page = doc[page_index]

            if on_progress:
                on_progress(
                    page_index / max(total_pages, 1),
                    f"Extracting page {page_number}/{total_pages} from {source_file}...",
                )

            table_chunks = []
            table_bboxes = []
            if extract_tables:
                table_chunks, table_bboxes = _extract_tables_from_page(
                    page, page_number, source_file, slug
                )

            blocks = _extract_page_text_blocks(page, exclude_bboxes=table_bboxes)
            paragraphs = combine_blocks_into_paragraphs(blocks)

            for para_idx, paragraph in enumerate(paragraphs):
                pieces = split_into_chunks(paragraph, chunk_size, chunk_overlap)
                for part_idx, piece in enumerate(pieces):
                    all_chunks.append({
                        "chunk_id": f"{slug}_p{page_number}_para{para_idx}_part{part_idx}",
                        "content": piece,
                        "metadata": {
                            "source_file": source_file,
                            "page": page_number,
                            "paragraph": para_idx,
                            "content_type": "text",
                            "review_required": False,
                        },
                    })
                    text_count += 1

            all_chunks.extend(table_chunks)
            table_count += len(table_chunks)
    finally:
        doc.close()

    # Deduplicate chunk IDs defensively if re-processing edge cases
    seen = set()
    unique_chunks = []
    for chunk in all_chunks:
        cid = chunk["chunk_id"]
        if cid not in seen:
            seen.add(cid)
            unique_chunks.append(chunk)

    stats = {
        "source_file": source_file,
        "pages": total_pages,
        "text_chunks": text_count,
        "table_chunks": table_count,
        "total_chunks": len(unique_chunks),
    }
    return unique_chunks, stats


def load_existing_chunks():
    """Load currently indexed chunks from research_metadata.json (or empty list)."""
    if not METADATA_PATH.exists():
        return []
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    return metadata.get("chunks", [])


def save_chunks_and_index(
    chunks,
    embedding_model,
    batch_size: int = DEFAULT_BATCH_SIZE,
    on_progress=None,
):
    """
    Embed chunks, build a normalized IndexFlatIP FAISS index, and save
    research.faiss, research_metadata.json, and unified_chunks.json.
    """
    if not chunks:
        raise ValueError("Cannot build an index with zero chunks.")

    if on_progress:
        on_progress(0.1, f"Generating embeddings for {len(chunks)} chunks...")

    texts = [chunk["content"] for chunk in chunks]
    embeddings = embedding_model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.ascontiguousarray(np.asarray(embeddings, dtype=np.float32))

    if on_progress:
        on_progress(0.75, "Building FAISS vector index...")

    vector_dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(vector_dim)
    index.add(embeddings)

    if on_progress:
        on_progress(0.9, "Saving index and metadata to disk...")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_PATH))

    metadata = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "index_type": "IndexFlatIP",
        "normalized_embeddings": True,
        "total_chunks": len(chunks),
        "chunks": chunks,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    with open(CORPUS_PATH, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=2, ensure_ascii=False)

    if on_progress:
        on_progress(1.0, f"Index saved with {index.ntotal} vectors.")

    return index, chunks


def save_uploaded_pdf(filename: str, data: bytes) -> Path:
    """Persist an uploaded PDF safely into data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    dest = RAW_DIR / safe_name
    dest.write_bytes(data)
    return dest


def ingest_pdfs(
    pdf_paths,
    embedding_model,
    mode: str = "append",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    extract_tables: bool = True,
    on_progress=None,
):
    """
    Process one or more PDF files and update or replace the FAISS vector DB.

    mode:
      - "append": keep existing papers, replacing prior chunks from any
                  re-uploaded filename.
      - "replace": rebuild the entire vector DB from only `pdf_paths`.
    """
    new_chunks = []
    file_stats = []
    uploaded_names = {Path(p).name for p in pdf_paths}
    total_files = max(len(pdf_paths), 1)

    for idx, pdf_path in enumerate(pdf_paths):
        def _file_progress(frac, msg, _idx=idx):
            if on_progress:
                overall = 0.05 + 0.50 * ((_idx + frac) / total_files)
                on_progress(overall, msg)

        chunks, stats = extract_chunks_from_pdf(
            pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            extract_tables=extract_tables,
            on_progress=_file_progress,
        )
        new_chunks.extend(chunks)
        file_stats.append(stats)

    if not new_chunks:
        raise ValueError(
            "No usable text or table chunks could be extracted from the uploaded PDF(s)."
        )

    if mode == "append":
        existing = load_existing_chunks()
        kept = [
            c for c in existing
            if c.get("metadata", {}).get("source_file") not in uploaded_names
        ]
        combined_chunks = kept + new_chunks
    elif mode == "replace":
        combined_chunks = new_chunks
    else:
        raise ValueError(f"Unsupported ingest mode: {mode}")

    # Guarantee unique chunk IDs across the whole corpus
    existing_ids = set()
    for chunk in combined_chunks:
        cid = chunk["chunk_id"]
        if cid in existing_ids:
            suffix = 1
            while f"{cid}_{suffix}" in existing_ids:
                suffix += 1
            chunk["chunk_id"] = f"{cid}_{suffix}"
        existing_ids.add(chunk["chunk_id"])

    def _index_progress(frac, msg):
        if on_progress:
            on_progress(0.55 + 0.45 * frac, msg)

    index, saved_chunks = save_chunks_and_index(
        combined_chunks,
        embedding_model=embedding_model,
        on_progress=_index_progress,
    )
    return index, saved_chunks, file_stats


def remove_paper(source_file: str, embedding_model, on_progress=None):
    """Remove all chunks belonging to `source_file` and rebuild the FAISS index."""
    existing = load_existing_chunks()
    remaining = [
        c for c in existing
        if c.get("metadata", {}).get("source_file") != source_file
    ]

    if not remaining:
        # Cleanly remove index files when the library becomes empty
        for path in (INDEX_PATH, METADATA_PATH, CORPUS_PATH):
            if path.exists():
                path.unlink()
        if on_progress:
            on_progress(1.0, f"Removed {source_file}. Index is now empty.")
        return None, []

    return save_chunks_and_index(
        remaining,
        embedding_model=embedding_model,
        on_progress=on_progress,
    )


def summarize_library(chunks):
    """Return per-paper statistics sorted by filename."""
    grouped = defaultdict(lambda: {"pages": set(), "text_chunks": 0, "table_chunks": 0, "total_chunks": 0})
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        source = meta.get("source_file", "Unknown")
        entry = grouped[source]
        entry["total_chunks"] += 1
        page = meta.get("page")
        if page is not None:
            entry["pages"].add(page)
        if meta.get("content_type") == "table_row":
            entry["table_chunks"] += 1
        else:
            entry["text_chunks"] += 1

    summary = []
    for source in sorted(grouped):
        entry = grouped[source]
        summary.append({
            "source_file": source,
            "pages": len(entry["pages"]),
            "text_chunks": entry["text_chunks"],
            "table_chunks": entry["table_chunks"],
            "total_chunks": entry["total_chunks"],
        })
    return summary
