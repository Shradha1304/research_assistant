"""
ResearchLens — Starlette + Uvicorn backend for the custom HTML/CSS/JS dashboard.

Reuses all existing src/ modules (ingest, bm25_search, reranker, search, generator,
extract_profile, comparison_engine, gap_reporter, paper_registry) with zero new deps.

Run:
    .venv\\Scripts\\python.exe server.py
Then open:
    http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
WEB_DIR = PROJECT_ROOT / "web"
INDEX_PATH = PROJECT_ROOT / "data" / "index" / "research.faiss"
METADATA_PATH = PROJECT_ROOT / "data" / "index" / "research_metadata.json"
EVAL_REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "latest_eval_report.json"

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


class AppState:
    """Thread-safe container for lazily loaded ML models, indices, and answer cache."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.loaded = False
        self.loading = False
        self.load_error: Optional[str] = None
        self.startup_seconds: float = 0.0

        self.modules: Dict[str, Any] = {}
        self.embedding_model: Any = None
        self.reranker: Any = None
        self.gemini_client: Any = None
        self.gemini_error: Optional[str] = None

        self.faiss_index: Any = None
        self.chunks: List[Dict[str, Any]] = []
        self.bm25: Any = None
        self.index_mtime: Optional[float] = None
        self.answer_cache: Dict[tuple, Dict[str, Any]] = {}

    def ensure_loaded(self) -> None:
        if self.loaded:
            self._sync_index_if_changed()
            return
        with self.lock:
            if self.loaded:
                return
            self.loading = True
            t0 = time.perf_counter()
            try:
                import faiss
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
                )
                from gap_reporter import format_gap_report_markdown, run_gap_analysis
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

                self.modules = {
                    "faiss": faiss,
                    "build_bm25_index": build_bm25_index,
                    "search_bm25": search_bm25,
                    "compare_papers": compare_papers,
                    "comparison_report_to_dataframes": comparison_report_to_dataframes,
                    "format_report_markdown": format_report_markdown,
                    "CORE_PROFILE_FIELDS": CORE_PROFILE_FIELDS,
                    "delete_profile": delete_profile,
                    "extract_paper_profile": extract_paper_profile,
                    "load_all_profiles": load_all_profiles,
                    "format_gap_report_markdown": format_gap_report_markdown,
                    "run_gap_analysis": run_gap_analysis,
                    "DEFAULT_GEMINI_MODEL": DEFAULT_GEMINI_MODEL,
                    "DEFAULT_THINKING_LEVEL": DEFAULT_THINKING_LEVEL,
                    "MAX_OUTPUT_TOKENS": MAX_OUTPUT_TOKENS,
                    "DEFAULT_CHUNK_SIZE": DEFAULT_CHUNK_SIZE,
                    "DEFAULT_CHUNK_OVERLAP": DEFAULT_CHUNK_OVERLAP,
                    "ingest_pdfs": ingest_pdfs,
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
                    "stream_answer": stream_answer,
                }

                try:
                    self.embedding_model = SentenceTransformer(
                        EMBEDDING_MODEL_NAME, local_files_only=True
                    )
                except OSError:
                    self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

                self.reranker = load_reranker(RERANKER_MODEL_NAME)

                try:
                    self.gemini_client = get_gemini_client()
                except Exception as exc:
                    self.gemini_error = str(exc)

                self._load_index_locked()
                self.startup_seconds = round(time.perf_counter() - t0, 2)
                self.loaded = True
                self.load_error = None
            except Exception as exc:
                self.load_error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                self.loading = False

    def _load_index_locked(self) -> None:
        if not INDEX_PATH.exists() or not METADATA_PATH.exists():
            self.faiss_index, self.chunks, self.bm25, self.index_mtime = None, [], None, None
            return
        index = self.modules["faiss"].read_index(str(INDEX_PATH))
        data = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        chunks = data.get("chunks", [])
        if not chunks or index.ntotal != len(chunks):
            self.faiss_index, self.chunks, self.bm25, self.index_mtime = None, [], None, None
            return
        self.faiss_index = index
        self.chunks = chunks
        self.bm25 = self.modules["build_bm25_index"](chunks)
        self.index_mtime = INDEX_PATH.stat().st_mtime

    def _sync_index_if_changed(self) -> None:
        disk_mtime = INDEX_PATH.stat().st_mtime if INDEX_PATH.exists() else None
        if disk_mtime != self.index_mtime:
            with self.lock:
                self._load_index_locked()
                self.answer_cache.clear()

    def set_active_index(self, index: Any, chunks: List[Dict[str, Any]]) -> None:
        with self.lock:
            self.faiss_index = index
            self.chunks = chunks
            self.bm25 = self.modules["build_bm25_index"](chunks) if chunks else None
            self.index_mtime = INDEX_PATH.stat().st_mtime if INDEX_PATH.exists() else None
            self.answer_cache.clear()

    def aliases(self) -> Dict[str, str]:
        if not self.chunks:
            return {}
        return self.modules["get_paper_aliases"](self.chunks)


STATE = AppState()


# ------------------------------------------------------------------
# Helper utilities (plain-English grouping for charts & summaries)
# ------------------------------------------------------------------

def _short_title(text: Optional[str], limit: int = 62) -> str:
    if not text:
        return "Untitled paper"
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def _classify_who(subject: str, role: str) -> str:
    s = (subject or "").lower()
    r = (role or "").lower()
    if "with ai" in s or "assisted" in s or "ai-assisted" in s or "ai +" in s:
        return "AI + Radiologists"
    if r == "comparator" or any(k in s for k in ("radiologist", "human", "reader", "doctor")):
        return "Radiologists Alone"
    return "AI Alone"


def _short_cohort_label(cohort: Optional[str]) -> str:
    if not cohort:
        return ""
    low = cohort.lower()
    if low in ("overall", "none", ""):
        return ""
    if "uk" in low and "screen" in low:
        return "UK screening"
    if "us" in low and "screen" in low:
        return "US screening"
    if "us" in low and "dataset" in low:
        return "US reader study"
    if "bcdr" in low or "external" in low:
        return "External test (BCDR)"
    if "realistic" in low or "screening" in low:
        return "Screening cohort"
    if "symmetric" in low:
        return "Symmetric cohort"
    return cohort if len(cohort) <= 24 else cohort[:23].rstrip() + "…"


def _primary_result(prof) -> str:
    headline_aucs = []
    for m in prof.headline_results:
        if "auc" in (m.metric_name or "").lower() and (m.role or "").lower() == "headline":
            try:
                headline_aucs.append((float(str(m.value).strip().rstrip("%")), m))
            except ValueError:
                pass
    if headline_aucs:
        headline_aucs.sort(key=lambda x: x[0], reverse=True)
        val, m = headline_aucs[0]
        tag = ""
        if m.cohort and "uk" in m.cohort.lower():
            tag = " (UK)"
        elif m.cohort and "us" in m.cohort.lower():
            tag = " (US)"
        elif "with ai" in (m.subject or "").lower():
            tag = " (w/ AI)"
        return f"AUC {val:.3f}{tag}"
    for m in prof.headline_results:
        if (m.role or "").lower() == "headline":
            return f"{m.metric_name} {m.value}"
    return "Not reported"


def _paper_sort_key(source_file: str, aliases: Dict[str, str]) -> int:
    a = aliases.get(source_file, "")
    if a.startswith("Paper "):
        tail = a.split()[-1]
        if tail.isdigit():
            return int(tail)
    return 999


def _retrieve_for_query(
    question: str,
    selected_paper: str = "All papers",
    semantic_top_k: int = 12,
    bm25_top_k: int = 10,
    rrf_top_k: int = 12,
):
    m = STATE.modules
    index, bm25, chunks = STATE.faiss_index, STATE.bm25, STATE.chunks
    paper_filter = None if selected_paper in ("", "All papers") else selected_paper

    table_result = None
    dataset_id = m["identify_dataset"](question)
    if dataset_id is not None:
        for ch in chunks:
            meta = ch.get("metadata", {})
            if paper_filter and meta.get("source_file") != paper_filter:
                continue
            if (
                meta.get("content_type") == "table_row"
                and str(meta.get("dataset", "")).upper() == dataset_id
            ):
                table_result = {
                    "score": None,
                    "chunk_id": ch["chunk_id"],
                    "content": ch["content"],
                    "metadata": meta,
                    "retrieval_method": "exact_dataset_metadata",
                }
                break

    q_vec = STATE.embedding_model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")

    target_papers: List[str] = []
    is_comparison = False
    if paper_filter is None:
        target_papers, is_comparison = m["resolve_target_papers"](question, chunks)

    if is_comparison and len(target_papers) >= 2:
        combined = [table_result] if table_result is not None else []
        seen = {item["chunk_id"] for item in combined}
        for paper in target_papers:
            p_k = min(index.ntotal, max(40, semantic_top_k * 5))
            p_scores, p_indices = index.search(q_vec, p_k)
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
                item for item in m["search_bm25"](question, bm25, chunks, top_k=len(chunks))
                if item.get("metadata", {}).get("source_file") == paper
            ][:bm25_top_k]
            p_rrf = m["reciprocal_rank_fusion"](p_sem, p_bm, k=60, top_k=max(6, rrf_top_k // 2))
            for item in p_rrf:
                if item["chunk_id"] not in seen:
                    combined.append(item)
                    seen.add(item["chunk_id"])
        return combined, target_papers

    if paper_filter is None and len(target_papers) == 1:
        paper_filter = target_papers[0]

    search_k = min(index.ntotal, max(40, semantic_top_k * 5)) if paper_filter else min(index.ntotal, semantic_top_k)
    scores, indices = index.search(q_vec, search_k)
    sem_results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        ch = chunks[int(idx)]
        meta = ch.get("metadata", {})
        if paper_filter and meta.get("source_file") != paper_filter:
            continue
        sem_results.append({
            "score": float(score),
            "chunk_id": ch["chunk_id"],
            "content": ch["content"],
            "metadata": meta,
            "retrieval_method": "semantic",
        })
        if len(sem_results) >= semantic_top_k:
            break

    bm_pool = m["search_bm25"](question, bm25, chunks, top_k=len(chunks) if paper_filter else bm25_top_k)
    bm_results = []
    for item in bm_pool:
        if paper_filter and item.get("metadata", {}).get("source_file") != paper_filter:
            continue
        bm_results.append(item)
        if len(bm_results) >= bm25_top_k:
            break

    hybrid = m["reciprocal_rank_fusion"](sem_results, bm_results, k=60, top_k=rrf_top_k)
    combined = [table_result] if table_result is not None else []
    seen = {item["chunk_id"] for item in combined}
    for item in hybrid:
        if item["chunk_id"] not in seen:
            combined.append(item)
            seen.add(item["chunk_id"])
    return combined, ([paper_filter] if paper_filter else target_papers)


def _get_indexed_profiles():
    lib = STATE.modules["summarize_library"](STATE.chunks)
    indexed_names = {p["source_file"] for p in lib}
    aliases = STATE.aliases()
    profs = [p for p in STATE.modules["load_all_profiles"]() if p.source_file in indexed_names]
    profs.sort(key=lambda p: _paper_sort_key(p.source_file, aliases))
    return lib, profs, aliases


def _build_dashboard_payload(selected_files: Optional[List[str]] = None) -> Dict[str, Any]:
    lib, all_profs, aliases = _get_indexed_profiles()
    indexed_names = [p["source_file"] for p in lib]
    prof_map = {p.source_file: p for p in all_profs}
    missing = [name for name in indexed_names if name not in prof_map]

    active = [p for p in all_profs if not selected_files or p.source_file in selected_files]
    active_map = {p.source_file: p for p in active}

    cards = []
    for p in all_profs:
        alias = aliases.get(p.source_file, p.source_file[:12])
        cards.append({
            "paper_id": p.paper_id,
            "source_file": p.source_file,
            "alias": alias,
            "label": f"{alias} ({p.year.value})" if p.year.value else alias,
            "year": p.year.value,
            "title": p.title.value or p.source_file,
            "short_title": _short_title(p.title.value or p.source_file, 66),
            "domain": p.research_domain.value or "Not reported",
            "short_domain": _short_title(p.research_domain.value or "", 48),
            "study_type": p.study_type.value or "Not reported",
            "dataset": p.dataset.value or "Unclear",
            "sample_size": p.sample_size.value or "Not specified",
            "models": p.models.value or "Not reported",
            "metrics": p.evaluation_metrics.value or "Not reported",
            "key_finding": p.key_finding.value or "Not reported",
            "limitations": p.limitations.value or "Not reported",
            "primary_result": _primary_result(p),
            "field_coverage": p.field_coverage,
            "evidence_coverage": p.evidence_coverage,
            "extraction_accuracy": p.extraction_accuracy,
            "strength_counts": p.strength_counts or {},
            "review_flags": p.review_flags or [],
            "unclear_fields": p.unclear_fields or [],
            "missing_fields": p.missing_fields or [],
            "schema_version": p.schema_version,
            "extraction_model": p.extraction_model,
            "extracted_at": p.extracted_at,
            "raw_profile": p.model_dump(),
        })

    head_to_head = []
    standalone_aucs = []
    for p in active:
        alias = aliases.get(p.source_file, p.source_file[:12])
        yr = f" ({p.year.value})" if p.year.value else ""
        by_cohort: Dict[str, List[Any]] = {}
        for met in p.headline_results:
            if "auc" not in (met.metric_name or "").lower():
                continue
            role = (met.role or "").lower()
            if role in ("training", "difference", "range"):
                continue
            try:
                val = float(str(met.value).strip().rstrip("%"))
            except ValueError:
                continue
            if not (0.45 <= val <= 1.0):
                continue
            if role in ("headline", "comparator"):
                ckey = (met.cohort or "overall").strip().lower()
                if ckey in ("none", ""):
                    ckey = "overall"
                by_cohort.setdefault(ckey, []).append((met, val))
            if role != "comparator" and _classify_who(met.subject, met.role) != "Radiologists Alone":
                cohort_txt = _short_cohort_label(met.cohort)
                if role == "external_test":
                    ctx = "External test set"
                elif _classify_who(met.subject, met.role) == "AI + Radiologists":
                    ctx = "AI-assisted doctors"
                elif "reader" in (met.cohort or "").lower() or "us dataset" in (met.cohort or "").lower():
                    ctx = "Enriched reader study"
                else:
                    ctx = "Stand-alone AI"
                standalone_aucs.append({
                    "label": f"{alias}{yr} · {cohort_txt}" if cohort_txt else f"{alias}{yr}",
                    "context": ctx,
                    "auc": val,
                    "subject": met.subject,
                    "ci": met.ci or "Not reported",
                    "strength": met.evidence_strength,
                    "source_file": p.source_file,
                })

        for items in by_cohort.values():
            ai_items = [(met, v) for met, v in items if _classify_who(met.subject, met.role) != "Radiologists Alone"]
            doc_items = [(met, v) for met, v in items if _classify_who(met.subject, met.role) == "Radiologists Alone"]
            if not ai_items or not doc_items:
                continue
            ai_m, ai_val = ai_items[0]
            doc_m, doc_val = doc_items[0]
            cohort_txt = _short_cohort_label(ai_m.cohort or doc_m.cohort)
            head_to_head.append({
                "label": f"{alias}{yr} · {cohort_txt}" if cohort_txt else f"{alias}{yr}",
                "ai_auc": ai_val,
                "human_auc": doc_val,
                "diff": round(ai_val - doc_val, 3),
                "ai_type": _classify_who(ai_m.subject, ai_m.role),
                "ai_subject": ai_m.subject,
                "human_subject": doc_m.subject,
                "ai_ci": ai_m.ci or "Not reported",
                "human_ci": doc_m.ci or "Not reported",
            })

    head_to_head.sort(key=lambda x: x["diff"], reverse=True)
    standalone_aucs.sort(key=lambda x: x["auc"], reverse=True)

    comparison = None
    gap_report = None
    sample_sizes = []
    compat_lookup: Dict[str, str] = {}
    if len(active) >= 2:
        rep = STATE.modules["compare_papers"](active)
        comparison = rep.model_dump()
        compat_lookup["sample_size"] = rep.sample_size_comparison.comparability
        for row in rep.study_characteristics:
            compat_lookup[row.field_name] = row.comparability
        auc_mcs = [mc for mc in rep.metric_comparisons if "auc" in mc.metric_name.lower()]
        if auc_mcs:
            compat_lookup["headline"] = auc_mcs[0].comparability

        for ss in rep.sample_sizes:
            if ss.numeric_value is None:
                continue
            p = active_map.get(ss.source_file)
            alias = aliases.get(ss.source_file, ss.source_file[:12])
            yr = f" ({p.year.value})" if p and p.year.value else ""
            sample_sizes.append({
                "label": f"{alias}{yr}",
                "count": int(ss.numeric_value),
                "entity": (ss.counted_entity or "units").capitalize(),
                "display": ss.raw_value.strip() if ss.raw_value else f"{int(ss.numeric_value):,} {ss.counted_entity}",
                "conflict": bool(ss.entity_conflict),
                "source_file": ss.source_file,
            })

        gap_rep = STATE.modules["run_gap_analysis"](active, comparison=rep)
        gap_report = gap_rep.model_dump()

    # Plain-English takeaways
    takeaways: List[str] = []
    if standalone_aucs:
        top = standalone_aucs[0]
        takeaways.append(f"Highest reported test AUC: <strong>{top['label']}</strong> achieved <strong>{top['auc']:.3f}</strong>.")
    if head_to_head:
        bits = [f"{h['label']} (<strong>+{h['diff']:.3f}</strong>)" for h in head_to_head if h["diff"] >= 0]
        if bits:
            takeaways.append(f"Same-study AI gains over doctors alone: {' · '.join(bits)}.")
    non_auc = [
        f"{aliases.get(p.source_file, p.source_file[:10])} ({p.headline_results[0].metric_name})"
        for p in active
        if p.headline_results and not any("auc" in (m.metric_name or "").lower() for m in p.headline_results)
    ]
    cautions = []
    entities = sorted({s["entity"].lower() for s in sample_sizes})
    if len(entities) > 1:
        cautions.append(f"sample sizes use different units ({', '.join(entities)})")
    if non_auc:
        cautions.append(f"{', '.join(non_auc)} report a different metric instead of AUC")
    if cautions:
        takeaways.append(f"Before comparing directly: {' and '.join(cautions)}.")

    return {
        "missing_profiles": missing,
        "cards": cards,
        "active_ids": [p.source_file for p in active],
        "head_to_head": head_to_head,
        "standalone_aucs": standalone_aucs,
        "sample_sizes": sample_sizes,
        "compat_lookup": compat_lookup,
        "takeaways": takeaways,
        "comparison": comparison,
        "gap_report": gap_report,
    }


# ------------------------------------------------------------------
# HTTP Route Handlers
# ------------------------------------------------------------------

async def serve_index(_request: Request) -> Response:
    return FileResponse(WEB_DIR / "index.html")


async def api_status(_request: Request) -> JSONResponse:
    if not STATE.loaded:
        # Kick off lazy loading in background so the UI never hangs
        if not STATE.loading:
            asyncio.create_task(run_in_threadpool(STATE.ensure_loaded))
        return JSONResponse({
            "ready": False,
            "loading": True,
            "error": STATE.load_error,
            "model_options": MODEL_OPTIONS,
        })

    await run_in_threadpool(STATE._sync_index_if_changed)
    lib = STATE.modules["summarize_library"](STATE.chunks)
    aliases = STATE.aliases()
    papers = [
        {
            "source_file": p["source_file"],
            "alias": aliases.get(p["source_file"], ""),
            "pages": p["pages"],
            "text_chunks": p["text_chunks"],
            "table_chunks": p["table_chunks"],
        }
        for p in lib
    ]
    papers.sort(key=lambda p: _paper_sort_key(p["source_file"], aliases))

    profs = [
        p for p in STATE.modules["load_all_profiles"]()
        if p.source_file in {x["source_file"] for x in papers}
    ]
    avg_qa = round(sum(p.extraction_accuracy for p in profs) / len(profs) * 100) if profs else None
    eval_mrr = None
    if EVAL_REPORT_PATH.exists():
        try:
            eval_data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
            eval_mrr = eval_data.get("retrieval_quality", {}).get("mrr")
        except Exception:
            pass

    return JSONResponse({
        "ready": True,
        "loading": False,
        "startup_seconds": STATE.startup_seconds,
        "papers": papers,
        "total_pages": sum(p["pages"] for p in papers),
        "total_vectors": int(STATE.faiss_index.ntotal) if STATE.faiss_index else 0,
        "total_table_rows": sum(p["table_chunks"] for p in papers),
        "profiles_count": len(profs),
        "avg_quote_accuracy": avg_qa,
        "eval_mrr": eval_mrr,
        "cached_answers": len(STATE.answer_cache),
        "gemini_ready": STATE.gemini_client is not None,
        "gemini_error": STATE.gemini_error,
        "default_model": STATE.modules["DEFAULT_GEMINI_MODEL"],
        "default_thinking": STATE.modules["DEFAULT_THINKING_LEVEL"],
        "default_max_tokens": STATE.modules["MAX_OUTPUT_TOKENS"],
        "default_chunk_size": STATE.modules["DEFAULT_CHUNK_SIZE"],
        "default_chunk_overlap": STATE.modules["DEFAULT_CHUNK_OVERLAP"],
        "model_options": MODEL_OPTIONS,
    })


async def api_dashboard(request: Request) -> JSONResponse:
    await run_in_threadpool(STATE.ensure_loaded)
    raw = request.query_params.get("papers", "").strip()
    selected = [p for p in raw.split("||") if p] if raw else None
    payload = await run_in_threadpool(_build_dashboard_payload, selected)
    return JSONResponse(payload)


async def api_eval(_request: Request) -> JSONResponse:
    if not EVAL_REPORT_PATH.exists():
        return JSONResponse({"available": False})
    data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    data["available"] = True
    return JSONResponse(data)


async def api_chunks(request: Request) -> JSONResponse:
    await run_in_threadpool(STATE.ensure_loaded)
    paper_filter = request.query_params.get("paper", "All papers")
    type_filter = request.query_params.get("type", "All")
    kw = request.query_params.get("q", "").strip().lower()
    limit = min(int(request.query_params.get("limit", "150")), 500)

    aliases = STATE.aliases()
    lib = STATE.modules["summarize_library"](STATE.chunks)
    composition = [
        {
            "alias": aliases.get(p["source_file"], p["source_file"][:12]),
            "source_file": p["source_file"],
            "text_chunks": p["text_chunks"],
            "table_chunks": p["table_chunks"],
        }
        for p in lib
    ]
    composition.sort(key=lambda x: _paper_sort_key(x["source_file"], aliases))

    # Histogram buckets (100-char bins up to 1000+)
    buckets = [0] * 10
    for ch in STATE.chunks:
        idx = min(len(ch["content"]) // 100, 9)
        buckets[idx] += 1
    hist = [
        {"range": f"{i*100}-{(i+1)*100}" if i < 9 else "900+", "count": c}
        for i, c in enumerate(buckets)
    ]

    matches = []
    for ch in STATE.chunks:
        meta = ch.get("metadata", {})
        if paper_filter not in ("", "All papers") and meta.get("source_file") != paper_filter:
            continue
        if type_filter not in ("", "All") and meta.get("content_type") != type_filter:
            continue
        if kw and kw not in ch["content"].lower():
            continue
        matches.append({
            "chunk_id": ch["chunk_id"],
            "alias": aliases.get(meta.get("source_file", ""), ""),
            "source_file": meta.get("source_file", "Unknown"),
            "page": meta.get("page", "N/A"),
            "type": meta.get("content_type", "text"),
            "chars": len(ch["content"]),
            "content": ch["content"],
        })

    return JSONResponse({
        "total": len(STATE.chunks),
        "matched": len(matches),
        "composition": composition,
        "histogram": hist,
        "chunks": matches[:limit],
    })


async def api_chat(request: Request) -> Response:
    await run_in_threadpool(STATE.ensure_loaded)
    body = await request.json()
    question = (body.get("question") or "").strip()
    if not question:
        return JSONResponse({"error": "Question is required."}, status_code=400)

    selected_paper = body.get("selected_paper") or "All papers"
    model_name = body.get("model") or STATE.modules["DEFAULT_GEMINI_MODEL"]
    thinking_level = body.get("thinking_level") or STATE.modules["DEFAULT_THINKING_LEVEL"]
    max_output_tokens = int(body.get("max_output_tokens") or STATE.modules["MAX_OUTPUT_TOKENS"])
    rerank_candidates = int(body.get("rerank_candidates") or 12)
    final_top_k = int(body.get("final_top_k") or 6)

    def _sse(event: str, data: Any) -> str:
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def _fmt_sources(results):
        aliases = STATE.aliases()
        out = []
        for rank, r in enumerate(results, start=1):
            meta = r.get("metadata", {})
            src = meta.get("source_file", "Unknown")
            out.append({
                "rank": rank,
                "alias": aliases.get(src, ""),
                "source_file": src,
                "page": meta.get("page", "N/A"),
                "dataset": meta.get("dataset"),
                "content_type": meta.get("content_type", "text"),
                "reranker_score": round(float(r["reranker_score"]), 3) if r.get("reranker_score") is not None else None,
                "retrieval_method": r.get("retrieval_method", ""),
                "chunk_id": r["chunk_id"],
                "content": r["content"],
            })
        return out

    cache_key = (
        STATE.modules["normalize_question"](question),
        selected_paper,
        model_name,
        thinking_level,
        final_top_k,
    )

    async def event_stream():
        if cache_key in STATE.answer_cache:
            cached = STATE.answer_cache[cache_key]
            yield _sse("token", {"text": cached["answer"]})
            yield _sse("done", {
                "cache_hit": True,
                "timing": "⚡ Cache hit · 0.000s",
                "sources": _fmt_sources(cached["sources"]),
            })
            return

        if STATE.gemini_client is None:
            yield _sse("error", {"message": "Gemini client not initialized. Check GEMINI_API_KEY in .env."})
            return
        if not STATE.faiss_index or not STATE.chunks:
            yield _sse("error", {"message": "No indexed papers yet. Upload a PDF first."})
            return

        t_total_start = time.perf_counter()

        def _retrieve_and_rerank():
            t0 = time.perf_counter()
            retrieved, target_papers = _retrieve_for_query(
                question=question,
                selected_paper=selected_paper,
                semantic_top_k=max(12, rerank_candidates),
                bm25_top_k=10,
                rrf_top_k=max(12, rerank_candidates),
            )
            t_ret = time.perf_counter() - t0

            t0 = time.perf_counter()
            pool = STATE.modules["rerank_results"](
                question,
                retrieved,
                STATE.reranker,
                top_k=max(final_top_k, len(retrieved)),
                max_candidates=rerank_candidates,
                prioritize_numerical=True,
            )
            final_res, _ = STATE.modules["ensure_complete_evidence"](
                question=question,
                model=STATE.embedding_model,
                index=STATE.faiss_index,
                bm25=STATE.bm25,
                chunks=STATE.chunks,
                reranker=STATE.reranker,
                reranked_results=pool,
                target_papers=target_papers,
                top_k=final_top_k,
            )
            t_rr = time.perf_counter() - t0
            return retrieved, final_res, t_ret, t_rr

        try:
            retrieved, reranked, t_retrieve, t_rerank = await run_in_threadpool(_retrieve_and_rerank)
            yield _sse("sources", {"sources": _fmt_sources(reranked)})

            t_gen_start = time.perf_counter()
            ttft = None
            collected: List[str] = []
            aliases = STATE.aliases()

            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _produce():
                try:
                    for delta in STATE.modules["stream_answer"](
                        question,
                        reranked,
                        client=STATE.gemini_client,
                        model_name=model_name,
                        thinking_level=thinking_level,
                        max_output_tokens=max_output_tokens,
                        paper_aliases=aliases,
                    ):
                        loop.call_soon_threadsafe(queue.put_nowait, ("token", delta))
                    loop.call_soon_threadsafe(queue.put_nowait, ("end", None))
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("err", f"{type(exc).__name__}: {exc}"))

            threading.Thread(target=_produce, daemon=True).start()

            while True:
                kind, payload = await queue.get()
                if kind == "token":
                    if ttft is None:
                        ttft = time.perf_counter() - t_gen_start
                    collected.append(payload)
                    yield _sse("token", {"text": payload})
                elif kind == "err":
                    yield _sse("error", {"message": payload})
                    return
                else:
                    break

            answer_text = "".join(collected)
            t_gen = time.perf_counter() - t_gen_start
            t_total = time.perf_counter() - t_total_start
            ttft_str = f"{ttft:.2f}s" if ttft is not None else "N/A"
            timing = (
                f"⏱ Retrieval {t_retrieve:.2f}s · "
                f"Rerank ({min(len(retrieved), rerank_candidates)}→{len(reranked)}) {t_rerank:.2f}s · "
                f"First token {ttft_str} · Gemini {t_gen:.2f}s · Total {t_total:.2f}s"
            )
            if answer_text.strip():
                STATE.answer_cache[cache_key] = {"answer": answer_text, "sources": reranked}
            yield _sse("done", {
                "cache_hit": False,
                "timing": timing,
                "sources": _fmt_sources(reranked),
                "cached_answers": len(STATE.answer_cache),
            })
        except Exception as exc:
            yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def api_upload(request: Request) -> JSONResponse:
    await run_in_threadpool(STATE.ensure_loaded)
    form = await request.form()
    mode = str(form.get("mode") or "append")
    chunk_size = int(form.get("chunk_size") or STATE.modules["DEFAULT_CHUNK_SIZE"])
    chunk_overlap = int(form.get("chunk_overlap") or STATE.modules["DEFAULT_CHUNK_OVERLAP"])
    extract_tables = str(form.get("extract_tables") or "true").lower() == "true"

    files = form.getlist("files")
    if not files:
        return JSONResponse({"error": "No PDF files uploaded."}, status_code=400)

    saved_paths = []
    for f in files:
        content = await f.read()
        dest = STATE.modules["save_uploaded_pdf"](f.filename, content)
        saved_paths.append(dest)

    def _process():
        new_index, new_chunks, file_stats = STATE.modules["ingest_pdfs"](
            saved_paths,
            embedding_model=STATE.embedding_model,
            mode=mode,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            extract_tables=extract_tables,
        )
        STATE.set_active_index(new_index, new_chunks)
        profile_logs = []
        if STATE.gemini_client is not None:
            for stat in file_stats:
                src = stat["source_file"]
                p_chunks = [c for c in new_chunks if c.get("metadata", {}).get("source_file") == src]
                try:
                    prof = STATE.modules["extract_paper_profile"](
                        src, p_chunks, client=STATE.gemini_client
                    )
                    profile_logs.append({"source_file": src, "ok": True, "quote_acc": prof.extraction_accuracy})
                except Exception as exc:
                    profile_logs.append({"source_file": src, "ok": False, "error": str(exc)})
        return int(new_index.ntotal), file_stats, profile_logs

    total_vectors, stats, profile_logs = await run_in_threadpool(_process)
    return JSONResponse({
        "ok": True,
        "total_vectors": total_vectors,
        "files": stats,
        "profiles": profile_logs,
    })


async def api_delete_paper(request: Request) -> JSONResponse:
    await run_in_threadpool(STATE.ensure_loaded)
    source_file = unquote(request.path_params["source_file"])

    def _remove():
        new_index, new_chunks = STATE.modules["remove_paper"](
            source_file, embedding_model=STATE.embedding_model
        )
        STATE.modules["delete_profile"](source_file)
        STATE.set_active_index(new_index, new_chunks)
        return int(new_index.ntotal) if new_index else 0

    total = await run_in_threadpool(_remove)
    return JSONResponse({"ok": True, "removed": source_file, "total_vectors": total})


async def api_extract_profiles(request: Request) -> JSONResponse:
    await run_in_threadpool(STATE.ensure_loaded)
    if STATE.gemini_client is None:
        return JSONResponse({"error": "Gemini client not initialized."}, status_code=400)
    body = await request.json()
    target = body.get("source_file")  # None -> missing, "__all__" -> all
    model_name = body.get("model") or STATE.modules["DEFAULT_GEMINI_MODEL"]

    def _run():
        lib, all_profs, _ = _get_indexed_profiles()
        existing = {p.source_file for p in all_profs}
        indexed = [p["source_file"] for p in lib]
        if target == "__all__":
            todo = indexed
        elif target:
            todo = [target]
        else:
            todo = [name for name in indexed if name not in existing]
        results = []
        for src in todo:
            p_chunks = [c for c in STATE.chunks if c.get("metadata", {}).get("source_file") == src]
            try:
                prof = STATE.modules["extract_paper_profile"](
                    src, p_chunks, client=STATE.gemini_client, model_name=model_name
                )
                results.append({
                    "source_file": src,
                    "ok": True,
                    "quote_acc": prof.extraction_accuracy,
                    "flags": len(prof.review_flags),
                })
            except Exception as exc:
                results.append({"source_file": src, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return results

    res = await run_in_threadpool(_run)
    return JSONResponse({"ok": True, "results": res})


async def api_clear_cache(_request: Request) -> JSONResponse:
    STATE.answer_cache.clear()
    return JSONResponse({"ok": True, "cached_answers": 0})


async def api_export(request: Request) -> Response:
    await run_in_threadpool(STATE.ensure_loaded)
    kind = request.path_params["kind"]
    fmt = request.path_params["fmt"]
    _, profs, aliases = _get_indexed_profiles()
    if len(profs) < 2:
        return PlainTextResponse("Need at least 2 extracted profiles.", status_code=400)
    rep = STATE.modules["compare_papers"](profs)

    if kind == "comparison":
        if fmt == "json":
            return Response(
                rep.model_dump_json(indent=2),
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="comparison_report.json"'},
            )
        if fmt == "md":
            return Response(
                STATE.modules["format_report_markdown"](rep),
                media_type="text/markdown",
                headers={"Content-Disposition": 'attachment; filename="comparison_report.md"'},
            )
        if fmt == "csv":
            buf = io.StringIO()
            cols = ["Question"] + [f"{aliases.get(p.source_file, p.source_file)} ({p.year.value or ''})".strip() for p in profs]
            writer = csv.writer(buf)
            writer.writerow(cols)
            row_defs = [
                ("What It Studied", lambda p: p.research_domain.value or ""),
                ("Study Design", lambda p: p.study_type.value or ""),
                ("Dataset Used", lambda p: p.dataset.value or ""),
                ("Sample Size", lambda p: p.sample_size.value or ""),
                ("Models Compared", lambda p: p.models.value or ""),
                ("Main Result", lambda p: _primary_result(p)),
                ("Key Takeaway", lambda p: p.key_finding.value or ""),
                ("Main Limitation", lambda p: p.limitations.value or ""),
            ]
            for label, fn in row_defs:
                writer.writerow([label] + [fn(p) for p in profs])
            return Response(
                buf.getvalue(),
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="paper_comparison.csv"'},
            )
    if kind == "gaps":
        gap_rep = STATE.modules["run_gap_analysis"](profs, comparison=rep)
        if fmt == "json":
            return Response(
                gap_rep.model_dump_json(indent=2),
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="gap_report.json"'},
            )
        if fmt == "md":
            return Response(
                STATE.modules["format_gap_report_markdown"](gap_rep),
                media_type="text/markdown",
                headers={"Content-Disposition": 'attachment; filename="gap_report.md"'},
            )
    return PlainTextResponse("Not found", status_code=404)


routes = [
    Route("/", serve_index),
    Route("/api/status", api_status),
    Route("/api/dashboard", api_dashboard),
    Route("/api/eval", api_eval),
    Route("/api/chunks", api_chunks),
    Route("/api/chat", api_chat, methods=["POST"]),
    Route("/api/upload", api_upload, methods=["POST"]),
    Route("/api/papers/{source_file:path}", api_delete_paper, methods=["DELETE"]),
    Route("/api/profiles/extract", api_extract_profiles, methods=["POST"]),
    Route("/api/cache/clear", api_clear_cache, methods=["POST"]),
    Route("/api/export/{kind}.{fmt}", api_export),
    Mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static"),
]

app = Starlette(routes=routes)

if __name__ == "__main__":
    print("ResearchLens web server starting at http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
