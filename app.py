"""
Streamlit UI for the Research Assistant RAG application.

Features:
- Instant initial page render (heavy ML imports happen inside a cached loader with a visible spinner)
- Upload one or more research paper PDFs
- Automatic text + table extraction, sentence-boundary chunking, and FAISS + BM25 indexing
- Add to existing paper library, replace library, or remove individual papers
- Hybrid retrieval (FAISS + BM25 + RRF + exact dataset lookup) + Cross-Encoder reranking
- Streaming Gemini answers with per-stage timing breakdown, source citations, and answer caching
- Chunk & Index Explorer tab to inspect extracted text and table chunks
"""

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
    page_title="Research Paper Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
INDEX_PATH = PROJECT_ROOT / "data" / "index" / "research.faiss"
METADATA_PATH = PROJECT_ROOT / "data" / "index" / "research_metadata.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

MODEL_OPTIONS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]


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
    from extract_profile import (
        CORE_PROFILE_FIELDS,
        delete_profile,
        extract_paper_profile,
        load_all_profiles,
        profiles_to_dataframe,
    )
    from comparison_engine import (
        compare_papers,
        comparison_report_to_dataframes,
        format_report_markdown,
    )
    from gap_reporter import (
        format_gap_report_markdown,
        gap_report_to_dataframe,
        run_gap_analysis,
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
    # Use comparison-aware per-paper retrieval when querying all papers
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

    # Semantic search (oversample when filtering by paper)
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


def render_sources(results):
    """Display retrieved source chunks cleanly inside an expander."""
    if not results:
        return

    with st.expander(f"Sources & Evidence ({len(results)} chunks)", expanded=False):
        for rank, result in enumerate(results, start=1):
            meta = result.get("metadata", {})
            paper = meta.get("source_file", "Unknown")
            page = meta.get("page", "N/A")
            dataset = meta.get("dataset")
            ctype = meta.get("content_type", "text")
            rerank_score = result.get("reranker_score")

            header_parts = [f"**[{rank}] {paper}**", f"Page {page}"]
            if dataset:
                header_parts.append(f"Dataset {dataset}")
            header_parts.append(f"`{ctype}`")
            if rerank_score is not None:
                header_parts.append(f"rerank: `{rerank_score:.3f}`")
            if result.get("retrieval_method") == "exact_dataset_metadata":
                header_parts.append("exact match")

            st.markdown(" · ".join(header_parts))
            st.caption(f"Chunk ID: `{result['chunk_id']}`")
            st.code(result["content"], language=None)


# ==================================================
# 4. RENDER HEADER IMMEDIATELY, THEN LOAD MODELS
# ==================================================

st.title("Research Paper Assistant")

models = load_shared_models()
ensure_session_state(models)

chunks = st.session_state["chunks"]
faiss_index = st.session_state["faiss_index"]
bm25 = st.session_state["bm25"]
library = models["summarize_library"](chunks)


# ==================================================
# 5. SIDEBAR: UPLOAD, LIBRARY & SETTINGS
# ==================================================

with st.sidebar:
    st.title("📚 Paper Library")

    st.subheader("Add Research Paper")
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

                # Auto-extract structured PaperProfile for each uploaded paper
                if models["gemini_client"] is not None:
                    for stat in file_stats:
                        src = stat["source_file"]
                        paper_chunks = [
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
                                paper_chunks,
                                client=models["gemini_client"],
                            )
                            st.write(
                                f"Profile extracted for `{src}` — "
                                f"field={int(prof.field_coverage * 100)}%, "
                                f"evidence={int(prof.evidence_coverage * 100)}%, "
                                f"quote_acc={int(prof.extraction_accuracy * 100)}% "
                                f"({len(prof.headline_results)} metrics, {len(prof.review_flags)} flags)"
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

    st.subheader(f"Indexed Papers ({len(library)})")
    if not library:
        st.info("No papers indexed yet. Upload a PDF above to build the vector database.")
    else:
        for paper in library:
            col_info, col_del = st.columns([5, 1])
            alias_label = models["get_paper_aliases"](chunks).get(paper["source_file"], "")
            with col_info:
                prefix = f"**{alias_label}:** " if alias_label else ""
                st.markdown(f"{prefix}**{paper['source_file']}**")
                st.caption(
                    f"{paper['pages']} pages · "
                    f"{paper['text_chunks']} text · "
                    f"{paper['table_chunks']} table"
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

    with st.expander("Retrieval & Model Settings", expanded=False):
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
        if st.button("Clear chat"):
            st.session_state["messages"] = []
            st.rerun()
    with col_b:
        if st.button("Clear cache"):
            st.session_state["answer_cache"] = {}
            st.toast("Answer cache cleared.")


# ==================================================
# 6. MAIN AREA
# ==================================================

m1, m2, m3, m4 = st.columns(4)
m1.metric("Indexed Papers", len(library))
m2.metric("Vector Chunks", faiss_index.ntotal if faiss_index else 0)
m3.metric("Active Model", selected_model)
m4.metric("Cached Answers", len(st.session_state["answer_cache"]))

if models["gemini_error"]:
    st.error(
        f"Gemini client failed to initialize: {models['gemini_error']}. "
        "Check that `GEMINI_API_KEY` is set in your `.env` file."
    )

tab_chat, tab_profiles, tab_explorer = st.tabs(
    ["💬 Ask Questions", "📊 Paper Profiles & Compare", "🧩 Chunk & Index Explorer"]
)

# -------- TAB 1: CHAT --------
with tab_chat:
    if not faiss_index or not chunks:
        st.info("Upload a research paper PDF in the sidebar and click **Process & Build Vector DB** to start querying.")
    else:
        if selected_paper != "All papers":
            st.caption(f"Querying only: **{selected_paper}**")

        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    if msg.get("timing"):
                        st.caption(msg["timing"])
                    if msg.get("sources"):
                        render_sources(msg["sources"])

        question = st.chat_input("Ask a question about your research paper(s)...")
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
                    timing_text = "Cache hit: 0.000s"
                    st.caption(timing_text)
                    render_sources(cached["sources"])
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
                    reranked, validation = models["ensure_complete_evidence"](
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
                            paper_aliases=models["get_paper_aliases"](chunks),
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
                            f"Retrieval: {t_retrieve:.3f}s | "
                            f"Rerank ({min(len(retrieved), rerank_candidates)}→{len(reranked)}): {t_rerank:.3f}s | "
                            f"Gemini TTFT: {ttft_str} | Gemini total: {t_gen:.2f}s | "
                            f"Total: {t_total:.2f}s"
                        )
                        st.caption(timing_text)
                        render_sources(reranked)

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


# -------- TAB 2: PAPER PROFILES & COMPARE --------
with tab_profiles:
    indexed_names = [p["source_file"] for p in library]
    profiles = [
        p for p in models["load_all_profiles"]()
        if p.source_file in indexed_names
    ]
    profile_map = {p.source_file: p for p in profiles}
    missing_profile_papers = [name for name in indexed_names if name not in profile_map]

    col_p1, col_p2, col_p3 = st.columns([2, 2, 2])
    with col_p1:
        st.caption(
            f"Extracted profiles: **{len(profiles)} / {len(indexed_names)}** indexed papers"
        )
    with col_p2:
        if st.button(
            f"Extract missing ({len(missing_profile_papers)})",
            disabled=not missing_profile_papers or models["gemini_client"] is None,
            type="primary",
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
    with col_p3:
        if st.button(
            "Re-extract all profiles",
            disabled=not indexed_names or models["gemini_client"] is None,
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
        st.info("No paper profiles extracted yet. Click **Extract missing** above (or upload a new PDF to auto-extract).")
    else:
        st.subheader("Structured Comparison Table")
        comp_df = models["profiles_to_dataframe"](profiles)
        st.dataframe(comp_df, hide_index=True)

        csv_bytes = comp_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Comparison CSV",
            data=csv_bytes,
            file_name="paper_comparison.csv",
            mime="text/csv",
        )

        # Formal Cross-Paper Comparison Engine (requires >= 2 profiles)
        if len(profiles) >= 2:
            st.divider()
            st.subheader("Formal Comparability Assessment")
            st.caption(
                "Rule-based comparability check (never compares values solely because both "
                "papers report the same field)."
            )
            report = models["compare_papers"](profiles)
            dfs = models["comparison_report_to_dataframes"](report)

            st.markdown("**Sample Size & Study Characteristics**")
            st.dataframe(dfs["study_df"], hide_index=True)

            if not dfs["metrics_df"].empty:
                st.markdown("**Normalized Quantitative Metrics**")
                st.dataframe(dfs["metrics_df"], hide_index=True)

            for mc in report.metric_comparisons:
                badge = {
                    "directly_comparable": "Directly comparable",
                    "partially_comparable": "Partially comparable",
                    "not_directly_comparable": "Not directly comparable",
                    "insufficient_evidence": "Insufficient evidence",
                }.get(mc.comparability, mc.comparability)
                st.markdown(
                    f"- **{mc.metric_name}** (`role={mc.role_scope}`): **{badge}**"
                    + (f" — {mc.delta_note}" if mc.delta_note else "")
                )
                for r in mc.reasons:
                    st.caption(f"  {r}")

            if report.within_paper_notes:
                with st.expander(f"Within-Paper Metric Distinctions ({len(report.within_paper_notes)})", expanded=False):
                    for wp in report.within_paper_notes:
                        if wp.classification == "potential_conflict":
                            st.warning(f"**{wp.source_file}** (`{wp.metric_name}`): {wp.note}")
                        else:
                            st.info(f"**{wp.source_file}** (`{wp.metric_name}`): {wp.note}")

            if report.review_flags:
                with st.expander(f"Comparison Review Flags ({len(report.review_flags)})", expanded=False):
                    for fl in report.review_flags:
                        st.warning(fl)

            dl_md, dl_json = st.columns(2)
            with dl_md:
                st.download_button(
                    "Download Comparison Markdown",
                    data=models["format_report_markdown"](report).encode("utf-8"),
                    file_name="comparison_report.md",
                    mime="text/markdown",
                )
            with dl_json:
                st.download_button(
                    "Download Comparison JSON",
                    data=report.model_dump_json(indent=2).encode("utf-8"),
                    file_name="comparison_report.json",
                    mime="application/json",
                )

            st.divider()
            st.subheader("Research Gap Analysis")
            gap_report = models["run_gap_analysis"](profiles, comparison=report)
            st.info(gap_report.scope_disclaimer)

            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Observed Gaps", gap_report.observed_count)
            g2.metric("Potential Gaps", gap_report.potential_count)
            g3.metric("Research Hypotheses", gap_report.hypothesis_count)
            g4.metric("Data-Quality Issues", gap_report.data_quality_count)

            gap_df = models["gap_report_to_dataframe"](gap_report)
            st.dataframe(gap_df, hide_index=True)

            for gf in gap_report.findings:
                with st.expander(
                    f"[{gf.gap_id}] {gf.title} · `{gf.level}` · validation=`{gf.validation_status}`",
                    expanded=False,
                ):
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

            if gap_report.data_quality_issues:
                with st.expander(
                    f"Input Data-Quality Issues ({gap_report.data_quality_count}) — not scientific research gaps",
                    expanded=False,
                ):
                    for dq in gap_report.data_quality_issues:
                        st.warning(f"**[{dq.gap_id}] {dq.title}:** {dq.description}")
                        if dq.suggested_direction:
                            st.caption(dq.suggested_direction)

            g_md, g_json = st.columns(2)
            with g_md:
                st.download_button(
                    "Download Gap Report Markdown",
                    data=models["format_gap_report_markdown"](gap_report).encode("utf-8"),
                    file_name="gap_report.md",
                    mime="text/markdown",
                )
            with g_json:
                st.download_button(
                    "Download Gap Report JSON",
                    data=gap_report.model_dump_json(indent=2).encode("utf-8"),
                    file_name="gap_report.json",
                    mime="application/json",
                )

        st.divider()
        st.subheader("Individual Paper Profiles (Evidence-Traceable)")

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

        for prof in profiles:
            header = (
                f"{prof.source_file} · "
                f"Field {int(prof.field_coverage * 100)}% · "
                f"Evidence {int(prof.evidence_coverage * 100)}% · "
                f"Quote Acc {int(prof.extraction_accuracy * 100)}% · "
                f"{len(prof.review_flags)} flags"
            )
            with st.expander(header, expanded=False):
                st.caption(
                    f"Schema `{prof.schema_version}` · Model `{prof.extraction_model}` · "
                    f"Extracted `{prof.extracted_at}`"
                )
                q1, q2, q3 = st.columns(3)
                q1.metric("Field Coverage", f"{int(prof.field_coverage * 100)}%")
                q2.metric("Evidence Coverage", f"{int(prof.evidence_coverage * 100)}%")
                q3.metric("Quote-Level Accuracy", f"{int(prof.extraction_accuracy * 100)}%")
                sc = prof.strength_counts or {}
                st.caption(
                    f"Evidence strength (tracked separately from numeric scores): "
                    f"**strong** {sc.get('strong', 0)} · "
                    f"**moderate** {sc.get('moderate', 0)} · "
                    f"**interpretive** {sc.get('interpretive', 0)} · "
                    f"**unverified** {sc.get('unverified', 0)}"
                )
                st.caption(
                    "Quote-Level Accuracy checks verbatim quotes, normalized numbers, and counted "
                    "units/entities automatically; it cannot verify scientific interpretation "
                    "(e.g., synthesized limitations remain labeled `interpretive`)."
                )
                if prof.unclear_fields:
                    st.info(f"Unclear fields (not counted as reported): {', '.join(prof.unclear_fields)}")
                if prof.missing_fields:
                    st.caption(f"Explicitly not reported: {', '.join(prof.missing_fields)}")
                if prof.review_flags:
                    st.warning("Review flags:\n- " + "\n- ".join(prof.review_flags))

                for fname in models["core_profile_fields"]:
                    field = getattr(prof, fname)
                    label = field_labels.get(fname, fname)
                    val_text = field.value if field.value else f"*{field.status}*"
                    pages_str = (
                        f" (p. {', '.join(str(e.page) for e in field.evidence)})"
                        if field.evidence
                        else ""
                    )
                    st.markdown(
                        f"**{label}:** {val_text}{pages_str} — `{field.evidence_strength}`"
                    )
                    if field.evidence:
                        with st.expander(f"Evidence for {label} ({len(field.evidence)})", expanded=False):
                            for ev in field.evidence:
                                st.caption(f"`{ev.chunk_id}` · Page {ev.page}")
                                st.code(ev.quote, language=None)

                if prof.headline_results:
                    st.markdown("**Extracted Quantitative Results**")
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
                    st.dataframe(m_df, hide_index=True)

                if st.button(
                    f"Re-extract {prof.source_file}",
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


# -------- TAB 3: CHUNK & INDEX EXPLORER --------
with tab_explorer:
    if not chunks:
        st.info("No chunks available yet. Upload and process a PDF first.")
    else:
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
                    "source_file": c.get("metadata", {}).get("source_file", "Unknown"),
                    "page": c.get("metadata", {}).get("page", "N/A"),
                    "type": c.get("metadata", {}).get("content_type", "text"),
                    "chars": len(c["content"]),
                    "preview": c["content"][:140].replace("\n", " "),
                }
                for c in filtered_chunks
            ])
            st.dataframe(df, hide_index=True)

            st.subheader("Inspect chunks")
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
