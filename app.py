"""
ResearchLens — Colorful Multi-Paper Scientific RAG & Comparative Dashboard.

Features:
- Instant initial page render (heavy ML imports happen inside a cached loader with a visible spinner)
- Upload one or more research paper PDFs with automatic text + table extraction & FAISS + BM25 indexing
- Hybrid retrieval (FAISS + BM25 + RRF + exact dataset lookup) + Cross-Encoder reranking + completeness fallback
- Streaming Gemini answers with clickable starter prompts, per-stage timing breakdown, source cards, and caching
- Rich interactive Altair comparative dashboard (AUC forest plot with 95% CIs, sample-size entity chart,
  comparability donut, profile quality & evidence strength charts, multi-paper filter)
- Dedicated Research Gaps & QA tab and 4-Dimension Evaluation Scorecard tab
- Corpus Explorer with composition & chunk-length visualizations
"""

import html
import json
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

# ==================================================
# 1. PAGE CONFIG (MUST BE FIRST — RENDERS IMMEDIATELY)
# ==================================================

st.set_page_config(
    page_title="ResearchLens · AI Research Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
INDEX_PATH = PROJECT_ROOT / "data" / "index" / "research.faiss"
METADATA_PATH = PROJECT_ROOT / "data" / "index" / "research_metadata.json"
EVAL_REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "latest_eval_report.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dashboard_charts import (  # noqa: E402
    make_auc_comparison_chart,
    make_chunk_length_histogram,
    make_clean_sample_size_bars,
    make_comparability_donut,
    make_corpus_composition_chart,
    make_eval_dimensions_chart,
    make_eval_query_chart,
    make_evidence_strength_chart,
    make_gap_breakdown_chart,
    make_head_to_head_chart,
    make_profile_quality_chart,
    make_simple_auc_bars,
)

MODEL_OPTIONS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]

BADGE_STYLES = {
    "directly_comparable": ("#DCFCE7", "#166534", "Directly comparable"),
    "partially_comparable": ("#FEF3C7", "#92400E", "Partially comparable"),
    "not_directly_comparable": ("#FEE2E2", "#991B1B", "Not directly comparable"),
    "insufficient_evidence": ("#E2E8F0", "#334155", "Insufficient evidence"),
    "strong": ("#DCFCE7", "#166534", "strong"),
    "moderate": ("#E0F2FE", "#075985", "moderate"),
    "interpretive": ("#FEF3C7", "#92400E", "interpretive"),
    "unverified": ("#FEE2E2", "#991B1B", "unverified"),
    "observed_gap": ("#FEE2E2", "#991B1B", "Observed Gap"),
    "potential_gap": ("#FEF3C7", "#92400E", "Potential Gap"),
    "research_hypothesis": ("#EDE9FE", "#5B21B6", "Research Hypothesis"),
    "supported": ("#DCFCE7", "#166534", "supported"),
    "weakly_supported": ("#FEF3C7", "#92400E", "weakly supported"),
    "needs_review": ("#FEE2E2", "#991B1B", "needs review"),
}

STARTER_QUESTIONS = [
    "Compare the AUC values reported in Paper 1 and Paper 2.",
    "What were the AUC values, confidence intervals and differences reported in both papers?",
    "In Paper 5, what AUC did the AI system achieve on the US screening data and in the six-reader enriched study?",
    "In Paper 4, how did mean radiologist AUC change when using AI support?",
]


def render_badge(key: str, label: str = None) -> str:
    bg, fg, default_label = BADGE_STYLES.get(key, ("#E2E8F0", "#334155", key))
    text = html.escape(label or default_label)
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
        f'background:{bg};color:{fg};font-size:0.76rem;font-weight:600;'
        f'margin-right:6px;letter-spacing:0.01em;">{text}</span>'
    )


def render_kpi_card(label: str, value: str, sublabel: str = "", accent: str = "#4F46E5") -> str:
    return (
        f'<div style="background:#FFFFFF;border-radius:14px;padding:14px 18px;'
        f'border:1px solid #E2E8F0;border-left:5px solid {accent};'
        f'box-shadow:0 2px 10px rgba(15,23,42,0.04);margin-bottom:8px;">'
        f'<div style="font-size:0.78rem;font-weight:600;color:#64748B;'
        f'text-transform:uppercase;letter-spacing:0.04em;">{html.escape(label)}</div>'
        f'<div style="font-size:1.65rem;font-weight:800;color:#0F172A;line-height:1.25;'
        f'margin-top:2px;">{html.escape(str(value))}</div>'
        f'<div style="font-size:0.76rem;color:#64748B;margin-top:2px;">{html.escape(sublabel)}</div>'
        f'</div>'
    )


def inject_custom_css():
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #F4F6FB 0%, #EEF2FF 100%);
        }
        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .rl-hero {
            background: linear-gradient(120deg, #312E81 0%, #4F46E5 45%, #0EA5E9 100%);
            border-radius: 18px;
            padding: 22px 28px;
            color: #FFFFFF;
            margin-bottom: 18px;
            box-shadow: 0 10px 28px rgba(79, 70, 229, 0.22);
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
        }
        .rl-hero h1 {
            margin: 0;
            font-size: 1.95rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .rl-hero p {
            margin: 4px 0 0 0;
            font-size: 0.94rem;
            color: #E0E7FF;
        }
        .rl-pill-row {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .rl-hero-pill {
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.30);
            color: #FFFFFF;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            backdrop-filter: blur(4px);
        }
        .rl-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 14px 18px;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin-bottom: 12px;
        }
        .rl-section-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #1E293B;
            margin: 10px 0 6px 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            padding: 10px 16px !important;
            border-radius: 10px 10px 0 0 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #4F46E5 !important;
            border-bottom: 3px solid #4F46E5 !important;
            background: rgba(79, 70, 229, 0.06) !important;
        }
        .rl-source-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #4F46E5;
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(paper_count: int = 0, vector_count: int = 0, active_model: str = ""):
    pills = []
    if paper_count:
        pills.append(f'<span class="rl-hero-pill">📚 {paper_count} Papers</span>')
    if vector_count:
        pills.append(f'<span class="rl-hero-pill">⚡ {vector_count:,} Vectors</span>')
    if active_model:
        pills.append(f'<span class="rl-hero-pill">🤖 {html.escape(active_model)}</span>')
    st.markdown(
        f"""
        <div class="rl-hero">
          <div>
            <h1>🔬 ResearchLens</h1>
            <p>Multi-Paper Scientific RAG · Evidence-Traceable Profiles · Formal Comparability &amp; Research Gap Dashboard</p>
          </div>
          <div class="rl-pill-row">{''.join(pills)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==================================================
# 2. LAZY-IMPORTED & CACHED MODELS (LOADED ONCE)
# ==================================================

@st.cache_resource(
    show_spinner="Loading embedding model, Cross-Encoder, and Gemini client (first launch takes ~20–30s)..."
)
def load_shared_models():
    """Import heavy ML libraries and load models once per server lifetime."""
    t0 = time.perf_counter()

    import faiss  # noqa: F401
    from sentence_transformers import SentenceTransformer

    from bm25_search import build_bm25_index, search_bm25
    from comparison_engine import (
        compare_papers,
        comparison_report_to_dataframes,
        format_report_markdown,
    )
    from extract_profile import (
        CORE_PROFILE_FIELDS,
        delete_profile,
        extract_paper_profile,
        load_all_profiles,
        profiles_to_dataframe,
    )
    from gap_reporter import (
        format_gap_report_markdown,
        gap_report_to_dataframe,
        run_gap_analysis,
    )
    from generator import (
        MAX_OUTPUT_TOKENS,
        MODEL_NAME as DEFAULT_GEMINI_MODEL,
        THINKING_LEVEL as DEFAULT_THINKING_LEVEL,
        get_client as get_gemini_client,
        stream_answer,
    )
    from ingest import (
        DEFAULT_CHUNK_OVERLAP,
        DEFAULT_CHUNK_SIZE,
        EMBEDDING_MODEL_NAME,
        ingest_pdfs,
        load_existing_chunks,
        remove_paper,
        save_uploaded_pdf,
        summarize_library,
    )
    from reranker import RERANKER_MODEL_NAME, load_reranker, rerank_results
    from search import (
        ensure_complete_evidence,
        get_paper_aliases,
        identify_dataset,
        normalize_question,
        reciprocal_rank_fusion,
        resolve_target_papers,
    )

    try:
        embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME, local_files_only=True
        )
    except OSError:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    reranker = load_reranker(RERANKER_MODEL_NAME)

    gemini_client = None
    gemini_error = None
    try:
        gemini_client = get_gemini_client()
    except Exception as exc:
        gemini_error = str(exc)

    return {
        "faiss": faiss,
        "embedding_model": embedding_model,
        "reranker": reranker,
        "gemini_client": gemini_client,
        "gemini_error": gemini_error,
        "startup_seconds": time.perf_counter() - t0,
        "default_gemini_model": DEFAULT_GEMINI_MODEL,
        "default_thinking_level": DEFAULT_THINKING_LEVEL,
        "default_max_output_tokens": MAX_OUTPUT_TOKENS,
        "default_chunk_size": DEFAULT_CHUNK_SIZE,
        "default_chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "build_bm25_index": build_bm25_index,
        "search_bm25": search_bm25,
        "stream_answer": stream_answer,
        "ingest_pdfs": ingest_pdfs,
        "load_existing_chunks": load_existing_chunks,
        "remove_paper": remove_paper,
        "save_uploaded_pdf": save_uploaded_pdf,
        "summarize_library": summarize_library,
        "rerank_results": rerank_results,
        "ensure_complete_evidence": ensure_complete_evidence,
        "get_paper_aliases": get_paper_aliases,
        "identify_dataset": identify_dataset,
        "normalize_question": normalize_question,
        "reciprocal_rank_fusion": reciprocal_rank_fusion,
        "resolve_target_papers": resolve_target_papers,
        "core_profile_fields": CORE_PROFILE_FIELDS,
        "delete_profile": delete_profile,
        "extract_paper_profile": extract_paper_profile,
        "load_all_profiles": load_all_profiles,
        "profiles_to_dataframe": profiles_to_dataframe,
        "compare_papers": compare_papers,
        "comparison_report_to_dataframes": comparison_report_to_dataframes,
        "format_report_markdown": format_report_markdown,
        "run_gap_analysis": run_gap_analysis,
        "gap_report_to_dataframe": gap_report_to_dataframe,
        "format_gap_report_markdown": format_gap_report_markdown,
    }


def load_index_from_disk(models):
    """Load FAISS index, chunks metadata, and build BM25 index in memory."""
    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        return None, [], None, None

    index = models["faiss"].read_index(str(INDEX_PATH))
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file).get("chunks", [])
    if not chunks or index.ntotal != len(chunks):
        return None, [], None, None

    bm25 = models["build_bm25_index"](chunks)
    mtime = INDEX_PATH.stat().st_mtime
    return index, chunks, bm25, mtime


def ensure_session_state(models):
    """Initialize session state keys and sync index with disk if needed."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("answer_cache", {})
    st.session_state.setdefault("index_loaded", False)
    st.session_state.setdefault("pending_question", None)

    disk_mtime = INDEX_PATH.stat().st_mtime if INDEX_PATH.exists() else None
    if (
        not st.session_state["index_loaded"]
        or st.session_state.get("index_mtime") != disk_mtime
    ):
        index, chunks, bm25, mtime = load_index_from_disk(models)
        st.session_state["faiss_index"] = index
        st.session_state["chunks"] = chunks
        st.session_state["bm25"] = bm25
        st.session_state["index_mtime"] = mtime
        st.session_state["index_loaded"] = True


def set_active_index(models, index, chunks):
    """Update in-memory FAISS, chunks, BM25, and clear stale cached answers."""
    st.session_state["faiss_index"] = index
    st.session_state["chunks"] = chunks
    st.session_state["bm25"] = models["build_bm25_index"](chunks) if chunks else None
    st.session_state["index_mtime"] = (
        INDEX_PATH.stat().st_mtime if INDEX_PATH.exists() else None
    )
    st.session_state["answer_cache"] = {}


def load_eval_report():
    if not EVAL_REPORT_PATH.exists():
        return None
    try:
        return json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


# ==================================================
# 3. RETRIEVAL PIPELINE (WITH OPTIONAL PAPER FILTER)
# ==================================================

def retrieve_for_query(
    models,
    question,
    index,
    bm25,
    chunks,
    selected_paper="All papers",
    semantic_top_k=8,
    bm25_top_k=6,
    rrf_top_k=8,
):
    """Hybrid FAISS + BM25 + RRF + exact dataset lookup with optional paper filter."""
    paper_filter = None if selected_paper == "All papers" else selected_paper

    table_result = None
    dataset_id = models["identify_dataset"](question)
    if dataset_id is not None:
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            if paper_filter and meta.get("source_file") != paper_filter:
                continue
            if (
                meta.get("content_type") == "table_row"
                and str(meta.get("dataset", "")).upper() == dataset_id
            ):
                table_result = {
                    "score": None,
                    "chunk_id": chunk["chunk_id"],
                    "content": chunk["content"],
                    "metadata": meta,
                    "retrieval_method": "exact_dataset_metadata",
                }
                break

    query_vec = models["embedding_model"].encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    target_papers = []
    is_comparison = False
    if paper_filter is None:
        target_papers, is_comparison = models["resolve_target_papers"](question, chunks)

    if is_comparison and len(target_papers) >= 2:
        combined = [table_result] if table_result is not None else []
        existing_ids = {item["chunk_id"] for item in combined}
        for paper in target_papers:
            p_k = min(index.ntotal, max(40, semantic_top_k * 5))
            p_scores, p_indices = index.search(query_vec, p_k)
            p_sem = []
            for score, idx in zip(p_scores[0], p_indices[0]):
                if idx == -1:
                    continue
                ch = chunks[int(idx)]
                if ch.get("metadata", {}).get("source_file") != paper:
                    continue
                p_sem.append({
                    "score": float(score),
                    "chunk_id": ch["chunk_id"],
                    "content": ch["content"],
                    "metadata": ch.get("metadata", {}),
                    "retrieval_method": "semantic",
                })
                if len(p_sem) >= semantic_top_k:
                    break
            p_bm = [
                item for item in models["search_bm25"](question, bm25, chunks, top_k=len(chunks))
                if item.get("metadata", {}).get("source_file") == paper
            ][:bm25_top_k]
            p_rrf = models["reciprocal_rank_fusion"](p_sem, p_bm, k=60, top_k=max(6, rrf_top_k // 2))
            for item in p_rrf:
                if item["chunk_id"] not in existing_ids:
                    combined.append(item)
                    existing_ids.add(item["chunk_id"])
        return combined, target_papers

    if paper_filter is None and len(target_papers) == 1:
        paper_filter = target_papers[0]

    search_k = (
        min(index.ntotal, max(40, semantic_top_k * 5))
        if paper_filter
        else min(index.ntotal, semantic_top_k)
    )
    scores, indices = index.search(query_vec, search_k)

    semantic_results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = chunks[int(idx)]
        meta = chunk.get("metadata", {})
        if paper_filter and meta.get("source_file") != paper_filter:
            continue
        semantic_results.append({
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
            "metadata": meta,
            "retrieval_method": "semantic",
        })
        if len(semantic_results) >= semantic_top_k:
            break

    bm25_pool = models["search_bm25"](
        question,
        bm25,
        chunks,
        top_k=len(chunks) if paper_filter else bm25_top_k,
    )
    bm25_results = []
    for item in bm25_pool:
        if paper_filter and item.get("metadata", {}).get("source_file") != paper_filter:
            continue
        bm25_results.append(item)
        if len(bm25_results) >= bm25_top_k:
            break

    hybrid_results = models["reciprocal_rank_fusion"](
        semantic_results,
        bm25_results,
        k=60,
        top_k=rrf_top_k,
    )

    combined = []
    if table_result is not None:
        combined.append(table_result)
    existing_ids = {item["chunk_id"] for item in combined}
    for item in hybrid_results:
        if item["chunk_id"] not in existing_ids:
            combined.append(item)
            existing_ids.add(item["chunk_id"])

    return combined, ([paper_filter] if paper_filter else target_papers)


def render_sources(results, paper_aliases=None):
    """Display retrieved source chunks as styled citation cards inside an expander."""
    if not results:
        return

    with st.expander(f"🔎 Sources & Evidence ({len(results)} chunks)", expanded=False):
        for rank, result in enumerate(results, start=1):
            meta = result.get("metadata", {})
            paper = meta.get("source_file", "Unknown")
            alias = (paper_aliases or {}).get(paper, "")
            page = meta.get("page", "N/A")
            dataset = meta.get("dataset")
            ctype = meta.get("content_type", "text")
            rerank_score = result.get("reranker_score")

            type_color = "#0D9488" if ctype == "table_row" else "#4F46E5"
            chips = [
                f'<span style="background:#EEF2FF;color:#3730A3;padding:2px 8px;border-radius:6px;font-size:0.75rem;font-weight:700;">#{rank}{(" · " + alias) if alias else ""}</span>',
                f'<span style="background:#E0F2FE;color:#075985;padding:2px 8px;border-radius:6px;font-size:0.75rem;font-weight:600;">Page {html.escape(str(page))}</span>',
                f'<span style="background:#F0FDFA;color:{type_color};padding:2px 8px;border-radius:6px;font-size:0.75rem;font-weight:600;">{html.escape(ctype)}</span>',
            ]
            if dataset:
                chips.append(
                    f'<span style="background:#FEF3C7;color:#92400E;padding:2px 8px;border-radius:6px;font-size:0.75rem;font-weight:600;">Dataset {html.escape(str(dataset))}</span>'
                )
            if rerank_score is not None:
                chips.append(
                    f'<span style="background:#DCFCE7;color:#166534;padding:2px 8px;border-radius:6px;font-size:0.75rem;font-weight:600;">rerank {rerank_score:.2f}</span>'
                )
            if result.get("retrieval_method") == "exact_dataset_metadata":
                chips.append(
                    '<span style="background:#EDE9FE;color:#5B21B6;padding:2px 8px;border-radius:6px;font-size:0.75rem;font-weight:600;">exact match</span>'
                )

            st.markdown(
                f'<div class="rl-source-card" style="border-left-color:{type_color};">'
                f'<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:4px;">'
                f'{" ".join(chips)}'
                f'<span style="font-size:0.82rem;font-weight:600;color:#0F172A;margin-left:4px;">{html.escape(paper)}</span>'
                f'</div>'
                f'<div style="font-size:0.72rem;color:#64748B;">Chunk ID: <code>{html.escape(result["chunk_id"])}</code></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.code(result["content"], language=None)


# ==================================================
# 4. RENDER HEADER IMMEDIATELY, THEN LOAD MODELS
# ==================================================

inject_custom_css()
hero_slot = st.empty()
with hero_slot.container():
    render_hero()

models = load_shared_models()
ensure_session_state(models)

chunks = st.session_state["chunks"]
faiss_index = st.session_state["faiss_index"]
bm25 = st.session_state["bm25"]
library = models["summarize_library"](chunks)
paper_aliases = models["get_paper_aliases"](chunks) if chunks else {}


# ==================================================
# 5. SIDEBAR: UPLOAD, LIBRARY & SETTINGS
# ==================================================

with st.sidebar:
    st.markdown("### 📚 Paper Library")

    with st.expander("➕ Add Research Paper(s)", expanded=not library):
        uploaded_files = st.file_uploader(
            "Upload PDF file(s)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Uploaded PDFs are saved to data/raw/, chunked (text + tables), embedded, and added to FAISS + BM25.",
        )
        ingest_mode_label = st.radio(
            "Index update mode",
            ["Add to existing library", "Replace entire library"],
            index=0,
        )
        ingest_mode = "append" if ingest_mode_label.startswith("Add") else "replace"

        with st.expander("Chunking settings", expanded=False):
            chunk_size = st.slider(
                "Chunk size (chars)", 400, 1600, models["default_chunk_size"], 50
            )
            chunk_overlap = st.slider(
                "Chunk overlap (chars)", 0, 400, models["default_chunk_overlap"], 25
            )
            extract_tables = st.checkbox("Auto-extract tables", value=True)

        if st.button(
            "Process & Build Vector DB",
            type="primary",
            disabled=not uploaded_files,
            width="stretch",
        ):
            with st.status("Processing uploaded paper(s)...", expanded=True) as status:
                progress_bar = st.progress(0.0)
                saved_paths = []
                for file in uploaded_files:
                    dest = models["save_uploaded_pdf"](file.name, file.getvalue())
                    saved_paths.append(dest)
                    st.write(f"Saved `{dest.name}`")

                def _on_progress(fraction, message):
                    progress_bar.progress(min(max(float(fraction), 0.0), 1.0))
                    status.update(label=message, state="running")

                try:
                    new_index, new_chunks, file_stats = models["ingest_pdfs"](
                        saved_paths,
                        embedding_model=models["embedding_model"],
                        mode=ingest_mode,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        extract_tables=extract_tables,
                        on_progress=_on_progress,
                    )
                    set_active_index(models, new_index, new_chunks)
                    for stat in file_stats:
                        st.write(
                            f"Indexed `{stat['source_file']}` — "
                            f"{stat['pages']} pages, "
                            f"{stat['text_chunks']} text chunks, "
                            f"{stat['table_chunks']} table chunks"
                        )

                    if models["gemini_client"] is not None:
                        for stat in file_stats:
                            src = stat["source_file"]
                            p_chunks = [
                                c for c in new_chunks
                                if c.get("metadata", {}).get("source_file") == src
                            ]
                            status.update(
                                label=f"Extracting structured profile for {src}...",
                                state="running",
                            )
                            try:
                                prof = models["extract_paper_profile"](
                                    src,
                                    p_chunks,
                                    client=models["gemini_client"],
                                )
                                st.write(
                                    f"Profile extracted for `{src}` — "
                                    f"field={int(prof.field_coverage * 100)}%, "
                                    f"evidence={int(prof.evidence_coverage * 100)}%, "
                                    f"quote_acc={int(prof.extraction_accuracy * 100)}%"
                                )
                            except Exception as p_exc:
                                st.warning(
                                    f"Indexed `{src}`, but profile extraction failed: "
                                    f"{type(p_exc).__name__}: {p_exc}"
                                )
                    else:
                        st.warning("Skipped auto profile extraction (Gemini client not initialized).")

                    status.update(
                        label=f"Vector DB ready ({new_index.ntotal} total vectors)!",
                        state="complete",
                        expanded=False,
                    )
                    st.rerun()
                except Exception as exc:
                    status.update(label="Ingestion failed", state="error")
                    st.error(f"{type(exc).__name__}: {exc}")

    st.divider()

    st.markdown(f"**Indexed Papers ({len(library)})**")
    if not library:
        st.info("No papers indexed yet. Upload a PDF above to build the vector database.")
    else:
        badge_colors = ["#4F46E5", "#0EA5E9", "#0D9488", "#7C3AED", "#F59E0B", "#EC4899"]
        for idx, paper in enumerate(library):
            col_info, col_del = st.columns([5, 1])
            alias_label = paper_aliases.get(paper["source_file"], f"P{idx + 1}")
            bcol = badge_colors[idx % len(badge_colors)]
            with col_info:
                st.markdown(
                    f'<div style="font-size:0.83rem;line-height:1.3;">'
                    f'<span style="background:{bcol};color:#FFFFFF;padding:1px 7px;border-radius:999px;'
                    f'font-size:0.70rem;font-weight:700;margin-right:5px;">{html.escape(alias_label)}</span>'
                    f'<strong>{html.escape(paper["source_file"])}</strong><br>'
                    f'<span style="color:#64748B;font-size:0.74rem;">'
                    f'{paper["pages"]} pages · {paper["text_chunks"]} text · {paper["table_chunks"]} table'
                    f'</span></div>',
                    unsafe_allow_html=True,
                )
            with col_del:
                if st.button(
                    "🗑️",
                    key=f"del_{paper['source_file']}",
                    help=f"Remove {paper['source_file']}",
                ):
                    with st.spinner(f"Removing {paper['source_file']}..."):
                        new_index, new_chunks = models["remove_paper"](
                            paper["source_file"],
                            embedding_model=models["embedding_model"],
                        )
                        models["delete_profile"](paper["source_file"])
                        set_active_index(models, new_index, new_chunks)
                    st.rerun()

    st.divider()

    with st.expander("⚙️ Retrieval & Model Settings", expanded=False):
        paper_options = ["All papers"] + [p["source_file"] for p in library]
        selected_paper = st.selectbox("Query scope", paper_options, index=0)

        rerank_candidates = st.slider("Rerank candidates", 4, 20, 12, 1)
        final_top_k = st.slider("Context chunks sent to Gemini", 2, 10, 6, 1)

        default_model = models["default_gemini_model"]
        default_model_idx = (
            MODEL_OPTIONS.index(default_model)
            if default_model in MODEL_OPTIONS
            else 0
        )
        selected_model = st.selectbox("Gemini model", MODEL_OPTIONS, index=default_model_idx)

        thinking_options = ["low", "medium", "high", "none"]
        default_think = models["default_thinking_level"].lower()
        default_think_idx = (
            thinking_options.index(default_think)
            if default_think in thinking_options
            else 0
        )
        thinking_level = st.selectbox("Thinking level", thinking_options, index=default_think_idx)
        max_output_tokens = st.slider(
            "Max output tokens", 128, 1024, models["default_max_output_tokens"], 64
        )

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Clear chat", width="stretch"):
            st.session_state["messages"] = []
            st.rerun()
    with col_b:
        if st.button("Clear cache", width="stretch"):
            st.session_state["answer_cache"] = {}
            st.toast("Answer cache cleared.")


# ==================================================
# 6. LIVE HERO BANNER & COLORED KPI CARDS
# ==================================================

with hero_slot.container():
    render_hero(
        paper_count=len(library),
        vector_count=faiss_index.ntotal if faiss_index else 0,
        active_model=selected_model,
    )

indexed_names = [p["source_file"] for p in library]
profiles = [
    p for p in models["load_all_profiles"]()
    if p.source_file in indexed_names
]
profile_map = {p.source_file: p for p in profiles}
missing_profile_papers = [name for name in indexed_names if name not in profile_map]
eval_report = load_eval_report()

avg_quote_acc = (
    f"{int(round(sum(p.extraction_accuracy for p in profiles) / len(profiles) * 100))}%"
    if profiles
    else "—"
)
eval_mrr = (
    f"{eval_report['retrieval_quality']['mrr']:.3f}"
    if eval_report and "retrieval_quality" in eval_report
    else "—"
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(
    render_kpi_card("Indexed Papers", str(len(library)), f"{sum(p['pages'] for p in library)} total pages", "#4F46E5"),
    unsafe_allow_html=True,
)
k2.markdown(
    render_kpi_card(
        "Vector Chunks",
        f"{faiss_index.ntotal if faiss_index else 0:,}",
        f"{sum(p['table_chunks'] for p in library)} table rows",
        "#0EA5E9",
    ),
    unsafe_allow_html=True,
)
k3.markdown(
    render_kpi_card(
        "Extracted Profiles",
        f"{len(profiles)} / {len(library)}",
        f"Avg quote acc: {avg_quote_acc}",
        "#10B981",
    ),
    unsafe_allow_html=True,
)
k4.markdown(
    render_kpi_card("Eval MRR", eval_mrr, "Latest gold benchmark", "#7C3AED"),
    unsafe_allow_html=True,
)
k5.markdown(
    render_kpi_card(
        "Cached Answers",
        str(len(st.session_state["answer_cache"])),
        f"Model: {selected_model}",
        "#F59E0B",
    ),
    unsafe_allow_html=True,
)

if models["gemini_error"]:
    st.error(
        f"Gemini client failed to initialize: {models['gemini_error']}. "
        "Check that `GEMINI_API_KEY` is set in your `.env` file."
    )

# Pre-compute shared comparison & gap reports once per rerun when >= 2 profiles exist
full_comparison_report = None
full_gap_report = None
if len(profiles) >= 2:
    full_comparison_report = models["compare_papers"](profiles)
    full_gap_report = models["run_gap_analysis"](profiles, comparison=full_comparison_report)


# ==================================================
# 7. MAIN 5-TAB DASHBOARD
# ==================================================

tab_chat, tab_compare, tab_gaps, tab_eval, tab_explorer = st.tabs([
    "💬 Ask Questions",
    "📊 Comparative Dashboard",
    "🔬 Research Gaps & QA",
    "📈 Eval Scorecard",
    "🧩 Corpus Explorer",
])


# -------- TAB 1: CHAT --------
with tab_chat:
    if not faiss_index or not chunks:
        st.info("Upload a research paper PDF in the sidebar and click **Process & Build Vector DB** to start querying.")
    else:
        if selected_paper != "All papers":
            alias = paper_aliases.get(selected_paper, "")
            st.markdown(
                f'{render_badge("moderate", f"Scoped to {alias}" if alias else "Filtered")} '
                f'<span style="font-size:0.86rem;color:#334155;"><strong>{html.escape(selected_paper)}</strong></span>',
                unsafe_allow_html=True,
            )

        if not st.session_state["messages"]:
            st.markdown(
                '<div class="rl-section-title">✨ Try a quick research question</div>',
                unsafe_allow_html=True,
            )
            scols = st.columns(2)
            for idx, sq in enumerate(STARTER_QUESTIONS):
                with scols[idx % 2]:
                    if st.button(f"💡 {sq}", key=f"starter_{idx}", width="stretch"):
                        st.session_state["pending_question"] = sq
                        st.rerun()

        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    if msg.get("timing"):
                        st.caption(msg["timing"])
                    if msg.get("sources"):
                        render_sources(msg["sources"], paper_aliases)

        chat_input_q = st.chat_input("Ask a question about your research paper(s)...")
        question = chat_input_q or st.session_state.pop("pending_question", None)
        if question:
            st.session_state["messages"].append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                cache_key = (
                    models["normalize_question"](question),
                    selected_paper,
                    selected_model,
                    thinking_level,
                    final_top_k,
                )

                if cache_key in st.session_state["answer_cache"]:
                    cached = st.session_state["answer_cache"][cache_key]
                    st.markdown(cached["answer"])
                    timing_text = "⚡ Cache hit: 0.000s"
                    st.caption(timing_text)
                    render_sources(cached["sources"], paper_aliases)
                    st.session_state["messages"].append({
                        "role": "assistant",
                        "content": cached["answer"],
                        "timing": timing_text,
                        "sources": cached["sources"],
                    })
                elif models["gemini_client"] is None:
                    st.error("Gemini client is not initialized. Please check `GEMINI_API_KEY` in `.env`.")
                else:
                    t_total_start = time.perf_counter()

                    t0 = time.perf_counter()
                    retrieved, target_papers = retrieve_for_query(
                        models=models,
                        question=question,
                        index=faiss_index,
                        bm25=bm25,
                        chunks=chunks,
                        selected_paper=selected_paper,
                        semantic_top_k=max(12, rerank_candidates),
                        bm25_top_k=10,
                        rrf_top_k=max(12, rerank_candidates),
                    )
                    t_retrieve = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    reranked_pool = models["rerank_results"](
                        question,
                        retrieved,
                        models["reranker"],
                        top_k=max(final_top_k, len(retrieved)),
                        max_candidates=rerank_candidates,
                        prioritize_numerical=True,
                    )
                    reranked, _ = models["ensure_complete_evidence"](
                        question=question,
                        model=models["embedding_model"],
                        index=faiss_index,
                        bm25=bm25,
                        chunks=chunks,
                        reranker=models["reranker"],
                        reranked_results=reranked_pool,
                        target_papers=target_papers,
                        top_k=final_top_k,
                    )
                    t_rerank = time.perf_counter() - t0

                    ttft_holder = {"ttft": None}
                    t_gen_start = time.perf_counter()

                    def _stream_with_timing():
                        for delta in models["stream_answer"](
                            question,
                            reranked,
                            client=models["gemini_client"],
                            model_name=selected_model,
                            thinking_level=thinking_level,
                            max_output_tokens=max_output_tokens,
                            paper_aliases=paper_aliases,
                        ):
                            if ttft_holder["ttft"] is None:
                                ttft_holder["ttft"] = time.perf_counter() - t_gen_start
                            yield delta

                    try:
                        answer_text = st.write_stream(_stream_with_timing())
                        t_gen = time.perf_counter() - t_gen_start
                        t_total = time.perf_counter() - t_total_start

                        ttft_str = (
                            f"{ttft_holder['ttft']:.2f}s"
                            if ttft_holder["ttft"] is not None
                            else "N/A"
                        )
                        timing_text = (
                            f"⏱️ Retrieval: {t_retrieve:.3f}s | "
                            f"Rerank ({min(len(retrieved), rerank_candidates)}→{len(reranked)}): {t_rerank:.3f}s | "
                            f"Gemini TTFT: {ttft_str} | Gemini total: {t_gen:.2f}s | "
                            f"Total: {t_total:.2f}s"
                        )
                        st.caption(timing_text)
                        render_sources(reranked, paper_aliases)

                        if isinstance(answer_text, str) and answer_text.strip():
                            st.session_state["answer_cache"][cache_key] = {
                                "answer": answer_text,
                                "sources": reranked,
                            }
                            st.session_state["messages"].append({
                                "role": "assistant",
                                "content": answer_text,
                                "timing": timing_text,
                                "sources": reranked,
                            })
                    except Exception as exc:
                        st.error(f"Gemini request failed: {type(exc).__name__}: {exc}")


# -------- TAB 2: COMPARATIVE DASHBOARD --------
with tab_compare:
    bar_c1, bar_c2, bar_c3 = st.columns([3, 1.4, 1.4])
    with bar_c1:
        st.caption(
            f"Extracted structured profiles: **{len(profiles)} / {len(indexed_names)}** indexed papers"
        )
    with bar_c2:
        if st.button(
            f"Extract missing ({len(missing_profile_papers)})",
            disabled=not missing_profile_papers or models["gemini_client"] is None,
            type="primary",
            width="stretch",
        ):
            with st.spinner("Extracting structured profile(s)..."):
                for src in missing_profile_papers:
                    p_chunks = [
                        c for c in chunks
                        if c.get("metadata", {}).get("source_file") == src
                    ]
                    try:
                        models["extract_paper_profile"](
                            src,
                            p_chunks,
                            client=models["gemini_client"],
                            model_name=selected_model,
                        )
                    except Exception as exc:
                        st.error(f"Failed for `{src}`: {type(exc).__name__}: {exc}")
            st.rerun()
    with bar_c3:
        if st.button(
            "Re-extract all",
            disabled=not indexed_names or models["gemini_client"] is None,
            width="stretch",
        ):
            with st.spinner("Re-extracting all structured profiles..."):
                for src in indexed_names:
                    p_chunks = [
                        c for c in chunks
                        if c.get("metadata", {}).get("source_file") == src
                    ]
                    try:
                        models["extract_paper_profile"](
                            src,
                            p_chunks,
                            client=models["gemini_client"],
                            model_name=selected_model,
                        )
                    except Exception as exc:
                        st.error(f"Failed for `{src}`: {type(exc).__name__}: {exc}")
            st.rerun()

    if not profiles:
        st.info("No paper profiles extracted yet. Click **Extract missing** above (or upload a PDF to auto-extract).")
    else:
        def _short_title(text, limit=58):
            if not text:
                return "Untitled paper"
            text = " ".join(text.split())
            return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"

        def _primary_result_text(prof):
            """Return one crisp headline result label for a paper card."""
            headline_aucs = []
            for m in prof.headline_results:
                if "auc" in (m.metric_name or "").lower() and (m.role or "").lower() == "headline":
                    try:
                        val = float(str(m.value).strip().rstrip("%"))
                        headline_aucs.append((val, m))
                    except ValueError:
                        pass
            if headline_aucs:
                headline_aucs.sort(key=lambda pair: pair[0], reverse=True)
                best_val, best_m = headline_aucs[0]
                tag = ""
                if best_m.cohort and "uk" in best_m.cohort.lower():
                    tag = " (UK)"
                elif best_m.cohort and "us" in best_m.cohort.lower():
                    tag = " (US)"
                elif "with ai" in (best_m.subject or "").lower():
                    tag = " (w/ AI)"
                return f"AUC {best_val:.3f}{tag}"
            for m in prof.headline_results:
                if (m.role or "").lower() == "headline":
                    return f"{m.metric_name} {m.value}"
            return "Not reported"

        def _paper_col_label(prof):
            alias = paper_aliases.get(prof.source_file, prof.source_file[:12])
            yr = f" ({prof.year.value})" if prof.year.value else ""
            return f"{alias}{yr}"

        selected_comp_files = st.multiselect(
            "Choose papers to compare",
            options=[p.source_file for p in profiles],
            default=[p.source_file for p in profiles],
            format_func=lambda f: (
                f"{paper_aliases.get(f, '')} ({profile_map[f].year.value or '?'}) · "
                f"{_short_title(profile_map[f].title.value or f, 44)}"
                if f in profile_map
                else f
            ),
        )
        active_profiles = [p for p in profiles if p.source_file in selected_comp_files]

        if not active_profiles:
            st.warning("Select at least one paper above to display the comparative dashboard.")
        else:
            active_profiles.sort(
                key=lambda p: (
                    int(paper_aliases[p.source_file].split()[-1])
                    if paper_aliases.get(p.source_file, "").startswith("Paper ")
                    and paper_aliases[p.source_file].split()[-1].isdigit()
                    else 999
                )
            )
            active_profile_map = {p.source_file: p for p in active_profiles}
            active_report = (
                models["compare_papers"](active_profiles)
                if len(active_profiles) >= 2
                else None
            )

            # -------- 1. AT-A-GLANCE PAPER CARDS --------
            st.markdown('<div class="rl-section-title">1. Papers at a Glance</div>', unsafe_allow_html=True)
            card_colors = ["#4F46E5", "#0EA5E9", "#0D9488", "#7C3AED", "#F59E0B", "#EC4899"]
            for start in range(0, len(active_profiles), 3):
                row_profs = active_profiles[start : start + 3]
                cols = st.columns(len(row_profs))
                for col, prof in zip(cols, row_profs):
                    c_idx = active_profiles.index(prof)
                    accent = card_colors[c_idx % len(card_colors)]
                    col_lbl = _paper_col_label(prof)
                    s_size = prof.sample_size.value if prof.sample_size.value else "Not specified"
                    main_res = _primary_result_text(prof)
                    domain_short = _short_title(prof.research_domain.value or "", 46)
                    flag_cnt = len(prof.review_flags)
                    qa_badge = (
                        render_badge("strong", f"✓ Verified ({int(prof.extraction_accuracy * 100)}%)")
                        if flag_cnt == 0
                        else render_badge("interpretive", f"⚠ {flag_cnt} item to check")
                    )
                    col.markdown(
                        f'<div style="background:#FFFFFF;border:1px solid #E2E8F0;'
                        f'border-top:5px solid {accent};border-radius:14px;padding:14px 16px;'
                        f'box-shadow:0 2px 10px rgba(15,23,42,0.04);min-height:178px;margin-bottom:10px;">'
                        f'<div style="font-size:0.78rem;font-weight:800;color:{accent};'
                        f'text-transform:uppercase;letter-spacing:0.04em;">{html.escape(col_lbl)}</div>'
                        f'<div style="font-size:0.93rem;font-weight:700;color:#0F172A;margin:4px 0 6px 0;line-height:1.3;">'
                        f'{html.escape(_short_title(prof.title.value or prof.source_file, 64))}</div>'
                        f'<div style="font-size:1.25rem;font-weight:800;color:#0F172A;margin:4px 0;">'
                        f'{html.escape(main_res)}</div>'
                        f'<div style="font-size:0.80rem;color:#475569;margin-bottom:6px;">'
                        f'<strong>Size:</strong> {html.escape(s_size)}<br>'
                        f'<strong>Focus:</strong> {html.escape(domain_short)}</div>'
                        f'{qa_badge}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            # -------- 2. PLAIN-ENGLISH KEY TAKEAWAYS --------
            takeaways = []
            best_ai_pair = None
            non_auc_papers = []
            for p in active_profiles:
                p_lbl = _paper_col_label(p)
                has_auc = False
                for m in p.headline_results:
                    if "auc" in (m.metric_name or "").lower() and (m.role or "").lower() == "headline":
                        has_auc = True
                        try:
                            val = float(str(m.value).strip().rstrip("%"))
                            if best_ai_pair is None or val > best_ai_pair[0]:
                                best_ai_pair = (val, p_lbl, m.cohort or "")
                        except ValueError:
                            pass
                if not has_auc and p.headline_results:
                    non_auc_papers.append(f"{p_lbl} ({p.headline_results[0].metric_name})")

            if best_ai_pair:
                val, p_lbl, coh = best_ai_pair
                coh_txt = f" on {coh}" if coh and coh.lower() != "overall" else ""
                takeaways.append(f"<li><strong>Highest reported test AUC:</strong> {html.escape(p_lbl)} achieved <strong>{val:.3f}</strong>{html.escape(coh_txt)}.</li>")

            ai_vs_doc_notes = []
            for p in active_profiles:
                p_lbl = _paper_col_label(p)
                for m in p.headline_results:
                    if (m.role or "").lower() == "difference":
                        ai_vs_doc_notes.append(f"{p_lbl}: <strong>{html.escape(m.value)}</strong> ({html.escape(m.subject)})")
            if ai_vs_doc_notes:
                takeaways.append(f"<li><strong>AI vs. radiologists gap:</strong> {' · '.join(ai_vs_doc_notes)}.</li>")

            if active_report is not None:
                entities = sorted({(s.counted_entity or "").lower() for s in active_report.sample_sizes if s.counted_entity})
                cautions = []
                if len(entities) > 1:
                    cautions.append(f"sample sizes use different units ({', '.join(entities)})")
                if non_auc_papers:
                    cautions.append(f"{', '.join(non_auc_papers)} report a different metric instead of AUC")
                if cautions:
                    takeaways.append(
                        f"<li><strong>Before comparing directly:</strong> {' and '.join(cautions)}.</li>"
                    )

            if takeaways:
                st.markdown(
                    '<div style="background:#EEF2FF;border:1px solid #C7D2FE;border-left:5px solid #4F46E5;'
                    'border-radius:12px;padding:12px 18px;margin:6px 0 14px 0;color:#1E293B;font-size:0.89rem;">'
                    '<strong style="color:#3730A3;">💡 Quick Summary</strong>'
                    '<ul style="margin:6px 0 0 18px;padding:0;line-height:1.55;">'
                    + "".join(takeaways)
                    + '</ul></div>',
                    unsafe_allow_html=True,
                )

            # -------- 3. CRYSTAL-CLEAR QUESTION-DRIVEN VISUALS --------
            st.markdown('<div class="rl-section-title">2. Visual Comparison</div>', unsafe_allow_html=True)

            # Visual A: Paired Head-to-Head (SAME cases!)
            h2h_chart, h2h_summaries = make_head_to_head_chart(active_profiles, paper_aliases)
            if h2h_chart is not None:
                with st.container(border=True):
                    st.altair_chart(h2h_chart, width="stretch", theme=None)
                    st.markdown(
                        '<div style="background:#ECFDF5;border:1px solid #A7F3D0;border-left:4px solid #10B981;'
                        'border-radius:10px;padding:10px 14px;font-size:0.86rem;color:#065F46;margin-top:6px;">'
                        '<strong>What to infer:</strong> Every study that tested AI and doctors on the <em>same</em> cases '
                        'found AI either outperformed doctors alone or improved them — '
                        + " · ".join(h2h_summaries)
                        + '.</div>',
                        unsafe_allow_html=True,
                    )

            # Visual B: Stand-Alone AI Test AUC across cohorts (honest 0..1 baseline!)
            simple_auc = make_simple_auc_bars(active_profiles, paper_aliases)
            if simple_auc is not None:
                ai_vals = []
                for p in active_profiles:
                    for m in p.headline_results:
                        if (
                            "auc" in (m.metric_name or "").lower()
                            and (m.role or "").lower() not in ("training", "difference", "range", "comparator")
                            and "without ai" not in (m.subject or "").lower()
                            and "mean human" not in (m.subject or "").lower()
                            and "101 radiologists" not in (m.subject or "").lower()
                        ):
                            try:
                                v = float(str(m.value).strip().rstrip("%"))
                                if 0.45 <= v <= 1.0:
                                    ai_vals.append(v)
                            except ValueError:
                                pass
                range_txt = (
                    f"<strong>{min(ai_vals):.3f} to {max(ai_vals):.3f}</strong>"
                    if len(ai_vals) >= 2
                    else (f"<strong>{ai_vals[0]:.3f}</strong>" if ai_vals else "reported values")
                )
                with st.container(border=True):
                    st.altair_chart(simple_auc, width="stretch", theme=None)
                    st.markdown(
                        '<div style="background:#EEF2FF;border:1px solid #C7D2FE;border-left:4px solid #4F46E5;'
                        'border-radius:10px;padding:10px 14px;font-size:0.86rem;color:#312E81;margin-top:6px;">'
                        f'<strong>What to infer:</strong> Across the selected cohorts, test AUC ranges from {range_txt}. '
                        'Do <strong>not</strong> assume the tallest bar is automatically the strongest AI model — '
                        'harder or biopsy-enriched test sets naturally give lower raw AUCs for both AI and doctors.'
                        '</div>',
                        unsafe_allow_html=True,
                    )

            # Visual C: Study Sizes with unit warning
            if active_report is not None:
                clean_ss = make_clean_sample_size_bars(
                    active_report.sample_sizes, active_profile_map, paper_aliases
                )
                if clean_ss is not None:
                    with st.container(border=True):
                        st.altair_chart(clean_ss, width="stretch", theme=None)
                        st.markdown(
                            '<div style="background:#FFFBEB;border:1px solid #FDE68A;border-left:4px solid #F59E0B;'
                            'border-radius:10px;padding:10px 14px;font-size:0.86rem;color:#92400E;margin-top:6px;">'
                            '<strong>What to infer:</strong> These studies count <strong>different things</strong> '
                            '(patients vs. exams vs. mammograms). One patient can have multiple exams, so you '
                            '<strong>cannot</strong> add these numbers together or rank dataset size blindly.'
                            '</div>',
                            unsafe_allow_html=True,
                        )

            # -------- 4. CLEAN SIDE-BY-SIDE TABLE (NO JARGON, NO FILENAMES) --------
            st.markdown('<div class="rl-section-title">3. Side-by-Side Summary Table</div>', unsafe_allow_html=True)
            st.caption("Plain-English summary — expand **Full Evidence-Traceable Paper Profiles** below for exact page numbers and verbatim quotes.")

            def _compat_text(key):
                return {
                    "directly_comparable": "🟢 Yes",
                    "partially_comparable": "🟡 Partly",
                    "not_directly_comparable": "🔴 No (different setup/units)",
                    "insufficient_evidence": "⚪ Unclear",
                }.get(key, "—")

            row_defs = [
                ("What It Studied", lambda p: p.research_domain.value or "Not reported", "research_domain"),
                ("Study Design", lambda p: p.study_type.value or "Not reported", "study_type"),
                ("Dataset Used", lambda p: p.dataset.value or "Unclear", "dataset"),
                ("Sample Size", lambda p: p.sample_size.value or "Not specified", "sample_size"),
                ("Models Compared", lambda p: p.models.value or "Not reported", "models"),
                ("Main Result", lambda p: _primary_result_text(p), "headline"),
                ("Key Takeaway", lambda p: p.key_finding.value or "Not reported", "key_finding"),
                ("Main Limitation", lambda p: p.limitations.value or "Not reported", "limitations"),
            ]

            compat_lookup = {}
            if active_report is not None:
                compat_lookup["sample_size"] = active_report.sample_size_comparison.comparability
                for row in active_report.study_characteristics:
                    compat_lookup[row.field_name] = row.comparability
                auc_mcs = [mc for mc in active_report.metric_comparisons if "auc" in mc.metric_name.lower()]
                if auc_mcs:
                    compat_lookup["headline"] = auc_mcs[0].comparability

            clean_rows = []
            for label, getter, field_key in row_defs:
                r = {"Question": label}
                for prof in active_profiles:
                    r[_paper_col_label(prof)] = getter(prof)
                if active_report is not None:
                    r["Directly Comparable?"] = (
                        _compat_text(compat_lookup[field_key])
                        if field_key in compat_lookup
                        else "—"
                    )
                clean_rows.append(r)

            clean_df = pd.DataFrame(clean_rows)
            st.dataframe(clean_df, hide_index=True, width="stretch")

            # -------- 5. COLLAPSED DEEP-DIVE SECTIONS --------
            st.markdown('<div class="rl-section-title">4. Deep Dive (Optional)</div>', unsafe_allow_html=True)

            if active_report is not None:
                with st.expander("⚙️ Advanced Comparability Rules, Metrics Table & Downloads", expanded=False):
                    dfs = models["comparison_report_to_dataframes"](active_report)
                    st.markdown("**All Extracted Quantitative Metrics**")
                    if not dfs["metrics_df"].empty:
                        st.dataframe(dfs["metrics_df"], hide_index=True, width="stretch")

                    st.markdown("**Rule-Based Comparability Decisions**")
                    for mc in active_report.metric_comparisons:
                        badge_html = render_badge(mc.comparability)
                        delta_html = (
                            f' <span style="color:#475569;">— {html.escape(mc.delta_note)}</span>'
                            if mc.delta_note
                            else ""
                        )
                        reasons_html = (
                            '<div style="font-size:0.80rem;color:#64748B;margin-top:4px;">'
                            + "<br>".join(html.escape(r) for r in mc.reasons)
                            + "</div>"
                            if mc.reasons
                            else ""
                        )
                        st.markdown(
                            f'<div class="rl-card">'
                            f'<strong>{html.escape(mc.metric_name)}</strong> '
                            f'<code style="font-size:0.78rem;">role={html.escape(mc.role_scope)}</code> &nbsp; '
                            f'{badge_html}{delta_html}{reasons_html}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    if active_report.within_paper_notes:
                        st.markdown("**Within-Paper Metric Distinctions**")
                        for wp in active_report.within_paper_notes:
                            if wp.classification == "potential_conflict":
                                st.warning(f"**{wp.source_file}** (`{wp.metric_name}`): {wp.note}")
                            else:
                                st.info(f"**{wp.source_file}** (`{wp.metric_name}`): {wp.note}")

                    dl1, dl2, dl3 = st.columns(3)
                    with dl1:
                        st.download_button(
                            "⬇️ Summary Table CSV",
                            data=clean_df.to_csv(index=False).encode("utf-8"),
                            file_name="paper_comparison.csv",
                            mime="text/csv",
                        )
                    with dl2:
                        st.download_button(
                            "⬇️ Full Report Markdown",
                            data=models["format_report_markdown"](active_report).encode("utf-8"),
                            file_name="comparison_report.md",
                            mime="text/markdown",
                        )
                    with dl3:
                        st.download_button(
                            "⬇️ Full Report JSON",
                            data=active_report.model_dump_json(indent=2).encode("utf-8"),
                            file_name="comparison_report.json",
                            mime="application/json",
                        )

            with st.expander("📊 Technical Charts (Forest Plot, Coverage & Evidence Strength)", expanded=False):
                forest = make_auc_comparison_chart(active_profiles, paper_aliases)
                if forest is not None:
                    st.altair_chart(forest, width="stretch", theme=None)
                tc1, tc2 = st.columns(2)
                with tc1:
                    qual_chart = make_profile_quality_chart(active_profiles, paper_aliases)
                    if qual_chart is not None:
                        st.altair_chart(qual_chart, width="stretch", theme=None)
                with tc2:
                    str_chart = make_evidence_strength_chart(active_profiles, paper_aliases)
                    if str_chart is not None:
                        st.altair_chart(str_chart, width="stretch", theme=None)
                if active_report is not None:
                    donut = make_comparability_donut(active_report)
                    if donut is not None:
                        st.altair_chart(donut, width="stretch", theme=None)

            # Individual Profiles inside one clean collapsed expander
            with st.expander(f"🧾 Full Evidence-Traceable Paper Profiles ({len(active_profiles)})", expanded=False):
                field_labels = {
                    "title": "Title",
                    "year": "Year",
                    "research_domain": "Research domain",
                    "study_type": "Study type",
                    "dataset": "Dataset",
                    "sample_size": "Sample size",
                    "models": "Models",
                    "evaluation_metrics": "Evaluation metrics",
                    "key_finding": "Key finding",
                    "limitations": "Limitations",
                }
                for prof in active_profiles:
                    col_lbl = _paper_col_label(prof)
                    st.markdown(
                        f"#### {col_lbl} — {_short_title(prof.title.value or prof.source_file, 72)}"
                    )
                    st.caption(
                        f"File: `{prof.source_file}` · Schema `{prof.schema_version}` · "
                        f"Field {int(prof.field_coverage * 100)}% · "
                        f"Evidence {int(prof.evidence_coverage * 100)}% · "
                        f"Quote Acc {int(prof.extraction_accuracy * 100)}% · "
                        f"{len(prof.review_flags)} flags"
                    )
                    if prof.review_flags:
                        st.warning("Review flags:\n- " + "\n- ".join(prof.review_flags))
                    for fname in models["core_profile_fields"]:
                        field = getattr(prof, fname)
                        label = field_labels.get(fname, fname)
                        val_text = html.escape(field.value) if field.value else f"<em>{html.escape(field.status)}</em>"
                        pages_str = (
                            f" (p. {', '.join(str(e.page) for e in field.evidence)})"
                            if field.evidence
                            else ""
                        )
                        st.markdown(
                            f"**{label}:** {val_text}{pages_str} {render_badge(field.evidence_strength)}",
                            unsafe_allow_html=True,
                        )
                        if field.evidence:
                            for ev in field.evidence:
                                st.caption(f"↳ `{ev.chunk_id}` · p. {ev.page}: \"{ev.quote}\"")
                    if prof.headline_results:
                        m_df = pd.DataFrame([
                            {
                                "Metric": m.metric_name,
                                "Role": m.role,
                                "Subject": m.subject,
                                "Cohort": m.cohort or "—",
                                "Value": m.value,
                                "CI": m.ci or "—",
                                "Strength": m.evidence_strength,
                                "Pages": ", ".join(str(e.page) for e in m.evidence) if m.evidence else "—",
                            }
                            for m in prof.headline_results
                        ])
                        st.dataframe(m_df, hide_index=True, width="stretch")
                    if st.button(
                        f"🔄 Re-extract {col_lbl}",
                        key=f"reextract_{prof.paper_id}",
                        disabled=models["gemini_client"] is None,
                    ):
                        with st.spinner(f"Re-extracting {prof.source_file}..."):
                            p_chunks = [
                                c for c in chunks
                                if c.get("metadata", {}).get("source_file") == prof.source_file
                            ]
                            models["extract_paper_profile"](
                                prof.source_file,
                                p_chunks,
                                client=models["gemini_client"],
                                model_name=selected_model,
                            )
                        st.rerun()
                    st.divider()


# -------- TAB 3: RESEARCH GAPS & QA --------
with tab_gaps:
    if full_gap_report is None:
        st.info("Extract at least **2 paper profiles** to generate the Research Gap & QA analysis.")
    else:
        st.info(full_gap_report.scope_disclaimer)

        g1, g2, g3, g4 = st.columns(4)
        g1.markdown(render_kpi_card("Observed Gaps", str(full_gap_report.observed_count), "Missing in analyzed sample", "#EF4444"), unsafe_allow_html=True)
        g2.markdown(render_kpi_card("Potential Gaps", str(full_gap_report.potential_count), "Patterns to investigate", "#F59E0B"), unsafe_allow_html=True)
        g3.markdown(render_kpi_card("Hypotheses", str(full_gap_report.hypothesis_count), "Needs broader review", "#7C3AED"), unsafe_allow_html=True)
        g4.markdown(render_kpi_card("Data-Quality Issues", str(full_gap_report.data_quality_count), "Separated from gaps", "#64748B"), unsafe_allow_html=True)

        gap_chart = make_gap_breakdown_chart(full_gap_report)
        with st.container(border=True):
            st.altair_chart(gap_chart, width="stretch", theme=None)

        st.markdown('<div class="rl-section-title">🔬 Scientific Findings</div>', unsafe_allow_html=True)
        gap_df = models["gap_report_to_dataframe"](full_gap_report)
        st.dataframe(gap_df, hide_index=True, width="stretch")

        for gf in full_gap_report.findings:
            with st.expander(f"[{gf.gap_id}] {gf.title}", expanded=False):
                st.markdown(
                    render_badge(gf.level) + render_badge(gf.validation_status)
                    + f'<span style="font-size:0.78rem;color:#64748B;">category: <code>{html.escape(gf.category)}</code></span>',
                    unsafe_allow_html=True,
                )
                st.markdown(gf.description)
                if gf.supporting_gap_ids:
                    st.caption(f"Motivated by: {', '.join(gf.supporting_gap_ids)}")
                if gf.suggested_direction:
                    st.markdown(f"**Suggested direction:** {gf.suggested_direction}")
                if gf.validation_notes:
                    st.caption("Validation notes: " + " | ".join(gf.validation_notes))
                if gf.evidence:
                    for ev in gf.evidence:
                        st.caption(f"`{ev.chunk_id}` · Page {ev.page}")
                        st.code(ev.quote, language=None)

        if full_gap_report.data_quality_issues:
            st.markdown(
                '<div class="rl-section-title">🛠️ Input Data-Quality Issues (Not Scientific Gaps)</div>',
                unsafe_allow_html=True,
            )
            for dq in full_gap_report.data_quality_issues:
                st.warning(f"**[{dq.gap_id}] {dq.title}:** {dq.description}")
                if dq.suggested_direction:
                    st.caption(dq.suggested_direction)

        g_md, g_json = st.columns(2)
        with g_md:
            st.download_button(
                "⬇️ Download Gap Report Markdown",
                data=models["format_gap_report_markdown"](full_gap_report).encode("utf-8"),
                file_name="gap_report.md",
                mime="text/markdown",
            )
        with g_json:
            st.download_button(
                "⬇️ Download Gap Report JSON",
                data=full_gap_report.model_dump_json(indent=2).encode("utf-8"),
                file_name="gap_report.json",
                mime="application/json",
            )


# -------- TAB 4: EVALUATION SCORECARD --------
with tab_eval:
    if not eval_report:
        st.info(
            "No evaluation report found yet. Run `.venv\\Scripts\\python.exe src\\eval_framework.py` "
            "to generate `data/eval/latest_eval_report.json`."
        )
    else:
        rq = eval_report.get("retrieval_quality", {})
        eq = eval_report.get("extraction_quality", {})
        cq = eval_report.get("comparison_quality", {})
        gq = eval_report.get("gap_quality", {})

        st.caption(
            f"Gold dataset `v{eval_report.get('gold_dataset_version', '1.0')}` · "
            f"Cases: **{rq.get('cases', 0)}** · "
            f"Generated: `{eval_report.get('generated_at', '—')}`"
        )

        e1, e2, e3, e4 = st.columns(4)
        e1.markdown(render_kpi_card("Retrieval MRR", f"{rq.get('mrr', 0):.3f}", f"Hit@5: {rq.get('hit_at_5', 0):.3f}", "#4F46E5"), unsafe_allow_html=True)
        e2.markdown(render_kpi_card("Recall@5 / @10", f"{rq.get('recall_at_5', 0):.3f}", f"Recall@10: {rq.get('recall_at_10', 0):.3f}", "#0EA5E9"), unsafe_allow_html=True)
        e3.markdown(render_kpi_card("Norm Precision@5", f"{rq.get('normalized_precision_at_5', 0):.3f}", f"Raw P@5: {rq.get('precision_at_5', 0):.3f}", "#10B981"), unsafe_allow_html=True)
        e4.markdown(render_kpi_card("Unit/Entity Acc", f"{eq.get('unit_entity_accuracy', 0):.3f}", f"False Comp: {cq.get('false_comparability_rate', 0):.3f}", "#7C3AED"), unsafe_allow_html=True)

        ec1, ec2 = st.columns([2, 3])
        with ec1:
            dim_chart = make_eval_dimensions_chart(eval_report)
            if dim_chart is not None:
                with st.container(border=True):
                    st.altair_chart(dim_chart, width="stretch", theme=None)
        with ec2:
            q_chart = make_eval_query_chart(eval_report)
            if q_chart is not None:
                with st.container(border=True):
                    st.altair_chart(q_chart, width="stretch", theme=None)

        st.markdown('<div class="rl-section-title">🎯 Per-Query Retrieval Breakdown</div>', unsafe_allow_html=True)
        if rq.get("details"):
            st.dataframe(pd.DataFrame(rq["details"]), hide_index=True, width="stretch")

        dc1, dc2 = st.columns(2)
        with dc1:
            st.markdown('<div class="rl-section-title">🧪 Extraction Details</div>', unsafe_allow_html=True)
            if eq.get("details"):
                st.dataframe(pd.DataFrame(eq["details"]), hide_index=True, width="stretch")
        with dc2:
            st.markdown('<div class="rl-section-title">⚖️ Comparison Checks</div>', unsafe_allow_html=True)
            if cq.get("details"):
                st.dataframe(pd.DataFrame(cq["details"]), hide_index=True, width="stretch")


# -------- TAB 5: CORPUS EXPLORER --------
with tab_explorer:
    if not chunks:
        st.info("No chunks available yet. Upload and process a PDF first.")
    else:
        ex1, ex2 = st.columns([3, 2])
        with ex1:
            comp_chart = make_corpus_composition_chart(library, paper_aliases)
            if comp_chart is not None:
                with st.container(border=True):
                    st.altair_chart(comp_chart, width="stretch", theme=None)
        with ex2:
            hist_chart = make_chunk_length_histogram(chunks)
            if hist_chart is not None:
                with st.container(border=True):
                    st.altair_chart(hist_chart, width="stretch", theme=None)

        col_f1, col_f2, col_f3 = st.columns([2, 1, 2])
        with col_f1:
            filter_paper = st.selectbox(
                "Filter by paper",
                ["All papers"] + [p["source_file"] for p in library],
                key="explorer_paper",
            )
        with col_f2:
            filter_type = st.selectbox(
                "Content type",
                ["All", "text", "table_row"],
                key="explorer_type",
            )
        with col_f3:
            keyword = st.text_input("Search chunk text", placeholder="e.g. AUC, dataset, specificity...")

        filtered_chunks = []
        kw_lower = keyword.strip().lower()
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            if filter_paper != "All papers" and meta.get("source_file") != filter_paper:
                continue
            if filter_type != "All" and meta.get("content_type") != filter_type:
                continue
            if kw_lower and kw_lower not in chunk["content"].lower():
                continue
            filtered_chunks.append(chunk)

        st.caption(f"Showing **{len(filtered_chunks)}** of **{len(chunks)}** chunks")

        if filtered_chunks:
            df = pd.DataFrame([
                {
                    "chunk_id": c["chunk_id"],
                    "paper": paper_aliases.get(c.get("metadata", {}).get("source_file", ""), ""),
                    "source_file": c.get("metadata", {}).get("source_file", "Unknown"),
                    "page": c.get("metadata", {}).get("page", "N/A"),
                    "type": c.get("metadata", {}).get("content_type", "text"),
                    "chars": len(c["content"]),
                    "preview": c["content"][:140].replace("\n", " "),
                }
                for c in filtered_chunks
            ])
            st.dataframe(df, hide_index=True, width="stretch")

            st.markdown('<div class="rl-section-title">🔎 Inspect Chunks</div>', unsafe_allow_html=True)
            for chunk in filtered_chunks[:25]:
                meta = chunk.get("metadata", {})
                title = (
                    f"{chunk['chunk_id']} · Page {meta.get('page', 'N/A')} · "
                    f"{meta.get('content_type', 'text')} · {len(chunk['content'])} chars"
                )
                with st.expander(title, expanded=False):
                    st.code(chunk["content"], language=None)
            if len(filtered_chunks) > 25:
                st.caption("Showing first 25 expandable chunk previews. Use filters above to narrow results.")
