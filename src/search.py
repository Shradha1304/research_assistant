
import json
import re
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from bm25_search import build_bm25_index, search_bm25
from generator import (
    MODEL_NAME as GEMINI_MODEL_NAME,
    get_client as get_gemini_client,
    stream_answer,
)
from paper_registry import get_aliases_for_files, resolve_alias_to_file
from reranker import (
    RERANKER_MODEL_NAME,
    is_metric_question,
    load_reranker,
    rerank_results,
)
from text_normalizer import has_numeric_evidence

# ==================================================
# 1. CONFIGURATION
# ==================================================

INDEX_PATH = Path("data/index/research.faiss")
METADATA_PATH = Path("data/index/research_metadata.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5
SEMANTIC_TOP_K = 14
BM25_TOP_K = 12
RRF_TOP_K = 16
PER_PAPER_RRF_TOP_K = 10
RERANK_CANDIDATES = 20
FINAL_TOP_K = 6


# ==================================================
# 2. LOAD COMPONENTS
# ==================================================

def load_components():

    index = faiss.read_index(str(INDEX_PATH))

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    chunks = metadata["chunks"]

    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata counts do not match.")

    try:
        model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    except OSError:
        model = SentenceTransformer(MODEL_NAME)

    print("Research assistant loaded.")
    print("Indexed vectors:", index.ntotal)

    return index, chunks, model


# ==================================================
# 3. EMBED QUERY
# ==================================================

def embed_query(question, model):

    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.ascontiguousarray(
        embedding.astype(np.float32)
    )


# ==================================================
# 4. SEMANTIC RETRIEVAL
# ==================================================

def semantic_search(question, model, index, chunks, top_k=SEMANTIC_TOP_K):

    query_embedding = embed_query(question, model)

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = chunks[int(idx)]

        results.append({
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
            "metadata": chunk["metadata"],
            "retrieval_method": "semantic"
        })

    return results


# ==================================================
# 5. IDENTIFY DATASET IN QUESTION
# ==================================================

def identify_dataset(question):

    match = re.search(
        r"\bdataset\s+([A-H](?:1|2)?)\b",
        question,
        re.IGNORECASE
    )

    if match:
        return match.group(1).upper()

    return None



# ==================================================
# 5. RECIPROCAL RANK FUSION
# ==================================================

def reciprocal_rank_fusion(
    semantic_results,
    bm25_results,
    k=60,
    top_k=TOP_K
):
    """
    Combine semantic and BM25 rankings using RRF.

    RRF uses ranking positions, not the original
    similarity scores.
    """

    fused_results = {}

    retrieval_lists = [
        ("semantic", semantic_results),
        ("bm25", bm25_results)
    ]

    for method, results in retrieval_lists:

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            # Create an entry for a new chunk.
            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    "chunk_id": chunk_id,
                    "content": result["content"],
                    "metadata": result.get("metadata", {}),
                    "rrf_score": 0.0,
                    "retrieval_method": "hybrid",
                    "source_ranks": {}
                }

            # Add this retrieval system's RRF contribution.
            fused_results[chunk_id]["rrf_score"] += (
                1 / (k + rank)
            )

            # Remember where this chunk appeared.
            fused_results[chunk_id]["source_ranks"][method] = rank

    # Sort by combined RRF score, highest first.
    ranked_results = sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]

# ==================================================
# HYBRID RETRIEVAL
# ==================================================

def get_indexed_papers(chunks):
    """Return sorted list of unique paper filenames in the corpus."""
    return sorted({
        c.get("metadata", {}).get("source_file", "Unknown")
        for c in chunks
    })


def get_paper_aliases(chunks):
    """Return persistent alias mapping {source_file: 'Paper N'}."""
    return get_aliases_for_files(get_indexed_papers(chunks))


def is_comparative_question(question):
    """Detect whether a question asks to compare or span multiple papers."""
    q = question or ""
    # Explicitly ignore single-paper "model comparison table" phrases
    if re.search(r"\b(?:model|ann)\s+comparison\s+table\b", q, re.IGNORECASE):
        if not re.search(r"\b(?:both|all)\s+papers?\b|\bpaper\s+\d+\b", q, re.IGNORECASE):
            return False

    return bool(re.search(
        r"\b("
        r"compare|versus|vs\.?|both\s+papers?|"
        r"across\s+(?:both|all\s+)?papers?|each\s+paper|all\s+papers?|"
        r"paper\s+\d+\s+(?:and|vs\.?|versus|compared\s+to)\s+paper\s+\d+|"
        r"differences?\s+between\s+(?:the\s+)?papers?"
        r")\b",
        q,
        re.IGNORECASE,
    ))


def resolve_target_papers(question, chunks):
    """
    Identify which paper(s) a question explicitly targets.

    Supports exact PDF filenames as well as 'Paper 1', 'Paper 2', etc.
    mapped deterministically to the sorted paper list.
    Returns (target_papers_list, is_comparison).
    """
    papers = get_indexed_papers(chunks)
    if not papers:
        return [], False

    q_lower = question.lower()
    matched = []

    # 1. Exact filename matches
    for paper in papers:
        if paper.lower() in q_lower:
            matched.append(paper)

    # 2. "Paper 1", "Paper 2", ... aliases resolved via persistent registry
    for match in re.finditer(r"\bpaper\s*(\d+)\b", q_lower):
        resolved = resolve_alias_to_file(int(match.group(1)), papers)
        if resolved and resolved not in matched:
            matched.append(resolved)

    comparative = is_comparative_question(question)

    if comparative:
        if len(matched) >= 2:
            return matched, True
        # "both papers" with >2 indexed papers deterministically targets [Paper 1, Paper 2]
        if re.search(r"\bboth\s+papers?\b", q_lower) and len(papers) > 2:
            first_two = [
                resolve_alias_to_file(i, papers)
                for i in (1, 2)
            ]
            first_two = [p for p in first_two if p]
            if len(first_two) == 2:
                return first_two, True
        return papers, True

    if matched:
        return matched, len(matched) > 1

    return [], False


def hybrid_search_for_paper(
    question,
    model,
    index,
    bm25,
    chunks,
    source_file=None,
    semantic_top_k=SEMANTIC_TOP_K,
    bm25_top_k=BM25_TOP_K,
    rrf_top_k=RRF_TOP_K,
):
    """
    Run FAISS + BM25 + RRF over either the full corpus (source_file=None)
    or strictly within one specified paper.
    """
    if source_file is None:
        sem_results = semantic_search(
            question, model, index, chunks, top_k=min(index.ntotal, semantic_top_k)
        )
        bm25_results = search_bm25(
            question, bm25, chunks, top_k=bm25_top_k
        )
    else:
        # Oversample FAISS to ensure enough candidates from the target paper
        search_k = min(index.ntotal, max(40, semantic_top_k * 5))
        sem_pool = semantic_search(question, model, index, chunks, top_k=search_k)
        sem_results = [
            r for r in sem_pool
            if r.get("metadata", {}).get("source_file") == source_file
        ][:semantic_top_k]

        bm25_pool = search_bm25(question, bm25, chunks, top_k=len(chunks))
        bm25_results = [
            r for r in bm25_pool
            if r.get("metadata", {}).get("source_file") == source_file
        ][:bm25_top_k]

    return reciprocal_rank_fusion(
        sem_results,
        bm25_results,
        k=60,
        top_k=rrf_top_k,
    )


def hybrid_search(question, model, index, bm25, chunks):
    """Run hybrid retrieval (comparison-aware when multiple papers are targeted)."""
    target_papers, is_comparison = resolve_target_papers(question, chunks)
    # Strip generic "Paper 1"/"Paper 2" aliases so they don't dilute BM25/embedding scores
    search_query = _strip_paper_aliases(question) if target_papers else question

    if is_comparison and len(target_papers) >= 2:
        merged = []
        seen_ids = set()
        for paper in target_papers:
            paper_hits = hybrid_search_for_paper(
                search_query,
                model,
                index,
                bm25,
                chunks,
                source_file=paper,
                semantic_top_k=SEMANTIC_TOP_K,
                bm25_top_k=BM25_TOP_K,
                rrf_top_k=PER_PAPER_RRF_TOP_K,
            )
            for hit in paper_hits:
                if hit["chunk_id"] not in seen_ids:
                    merged.append(hit)
                    seen_ids.add(hit["chunk_id"])
        return merged

    if len(target_papers) == 1:
        return hybrid_search_for_paper(
            search_query,
            model,
            index,
            bm25,
            chunks,
            source_file=target_papers[0],
            semantic_top_k=SEMANTIC_TOP_K,
            bm25_top_k=BM25_TOP_K,
            rrf_top_k=RRF_TOP_K,
        )

    return hybrid_search_for_paper(
        search_query,
        model,
        index,
        bm25,
        chunks,
        source_file=None,
        semantic_top_k=SEMANTIC_TOP_K,
        bm25_top_k=BM25_TOP_K,
        rrf_top_k=RRF_TOP_K,
    )


def _strip_paper_aliases(question):
    """Remove generic 'Paper 1' / 'Paper 2' labels for cleaner fallback retrieval."""
    cleaned = re.sub(r"\bpaper\s*\d+\b", "", question, flags=re.IGNORECASE)
    return " ".join(cleaned.split()) or question


_RANGE_SPAN_RE = re.compile(
    r"\b\d+\.\d+\s*(?:to|-)\s*\d+\.\d+\b",
    re.IGNORECASE,
)
_CI_NUMERIC_RE = re.compile(
    r"(?:95%\s*(?:confidence\s+interval|ci)[^.\n]{0,30}?\d+\.\d+\s*(?:to|-)\s*\d+\.\d+)"
    r"|\(\s*\d+\.\d+\s*,\s*95%\s*ci\s*[=:]?\s*\d+\.\d+\s*(?:to|-)\s*\d+\.\d+\s*\)",
    re.IGNORECASE,
)
_STAT_THRESHOLD_RE = re.compile(
    r"(?:margin\s+(?:of|was|at)|p[\s=<>≤≥]+|alpha\s*=|greater\s+than|less\s+than|below|above|exceed(?:s|ed)?)\s*[+-]?\d+\.\d+",
    re.IGNORECASE,
)
_AUC_TERM_RE = re.compile(
    r"\b(?:auc|auroc|area\s+under\s+the\s+(?:roc|receiver\s+operating\s+characteristic)\s+curve)\b",
    re.IGNORECASE,
)
_DIFF_VALUE_RE = re.compile(
    r"(?:difference[s]?\s+(?:was|were|of|=|is|ranging|ranged)|auc\s+difference\s+(?:was|of|=)|"
    r"between\s+[+-]?\d+\.\d+\s+and\s+[+-]?\d+\.\d+)",
    re.IGNORECASE,
)
_RESULTS_OR_ABSTRACT_RE = re.compile(
    r"\b(?:results?|overall\s+performance|primary\s+endpoint|study\s+\d+|table\s+\d+)\b",
    re.IGNORECASE,
)
_METHOD_ONLY_RE = re.compile(
    r"\b(?:noninferiority\s+margin|null\s+hypothesis|computed\s+following|"
    r"u-statistics|intended\s+to\s+be\s+descriptive|would\s+be\s+concluded\s+if|"
    r"not\s+adjusted\s+for\s+(?:testing\s+)?multiple\s+hypotheses)\b",
    re.IGNORECASE,
)


def classify_evidence_type(content, metadata=None):
    """
    Classify a chunk's general quantitative evidence type without
    memorizing paper-specific values.

    Returns dict of booleans:
      - has_headline_auc: explicit point-estimate AUC result (not a range/margin)
      - has_ci_numeric: explicit numeric confidence interval bounds
      - has_diff_value: explicit reported numeric difference
      - is_results_or_abstract: from abstract/page 1, Results, or table_row
      - is_method_only: methodology/hypothesis wording without headline CI/AUC
      - is_discussion_range: range-only discussion across datasets/literature
    """
    text = content or ""
    meta = metadata or {}
    page = meta.get("page")
    ctype = meta.get("content_type", "text")

    has_auc_term = bool(_AUC_TERM_RE.search(text))
    has_ci_numeric = bool(_CI_NUMERIC_RE.search(text))
    has_diff_value = bool(
        _DIFF_VALUE_RE.search(text)
        and re.search(r"[+-]?\d+\.\d+", text)
        and not re.search(r"difference\s*\([^)]*\)\s*(?:was|is)?\s*greater\s+than\s+0\b", text, re.IGNORECASE)
    )

    # Remove explicit numeric CI ranges, generic range spans, and stat thresholds
    # before scanning for standalone headline point-estimate metrics (0.50–1.00).
    cleaned = _STAT_THRESHOLD_RE.sub(" ", text)
    cleaned_no_ranges = re.sub(
        r"\b(?:rang(?:e|ed|ing)\s+from\s+|between\s+)?\d+\.\d+\s*(?:to|-|and)\s*\d+\.\d+\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Also remove numbers right after 'to' / 'and' inside CI bounds
    point_decimals = []
    if has_auc_term:
        for match in re.finditer(r"\b(\d+\.\d+)\b", cleaned_no_ranges):
            val = float(match.group(1))
            if 0.50 <= val <= 1.00:
                point_decimals.append(val)

    has_headline_auc = bool(point_decimals)
    is_results_or_abstract = bool(
        page == 1
        or ctype == "table_row"
        or _RESULTS_OR_ABSTRACT_RE.search(text)
    )
    is_method_only = bool(
        _METHOD_ONLY_RE.search(text) and not has_headline_auc and not has_ci_numeric
    )
    is_discussion_range = bool(
        not has_headline_auc
        and has_auc_term
        and _RANGE_SPAN_RE.search(text)
    )

    return {
        "has_headline_auc": has_headline_auc,
        "has_ci_numeric": has_ci_numeric,
        "has_diff_value": has_diff_value,
        "is_results_or_abstract": is_results_or_abstract,
        "is_method_only": is_method_only,
        "is_discussion_range": is_discussion_range,
    }


def _question_requirements(question):
    """Detect general metric evidence requirements from question wording."""
    q = question or ""
    return {
        "needs_metric": is_metric_question(q),
        "needs_auc": bool(_AUC_TERM_RE.search(q)),
        "needs_ci": bool(re.search(r"\b(?:confidence\s+intervals?|ci)\b", q, re.IGNORECASE)),
        "needs_diff": bool(re.search(r"\bdifferences?\b", q, re.IGNORECASE)),
    }


def _chunk_satisfies_requirements(chunk, reqs):
    """Return True if a single chunk satisfies the question's evidence role."""
    content = chunk.get("content", "")
    meta = chunk.get("metadata", {})
    if not reqs["needs_metric"]:
        return True

    ev = classify_evidence_type(content, meta)

    if reqs["needs_auc"]:
        if not ev["has_headline_auc"] or ev["is_method_only"]:
            return False
        if reqs["needs_ci"] and not ev["has_ci_numeric"]:
            return False
        return True

    if reqs["needs_ci"]:
        return ev["has_ci_numeric"]
    if reqs["needs_diff"]:
        return ev["has_diff_value"]
    return has_numeric_evidence(content)


def _paper_evidence_status(paper_chunks, reqs):
    """
    Evaluate whether a paper's retrieved chunks together satisfy all
    evidence requirements for the question (returns (ok, missing_label)).
    """
    if not paper_chunks:
        return False, "missing"

    if not reqs["needs_metric"]:
        return True, ""

    ev_list = [
        classify_evidence_type(r.get("content", ""), r.get("metadata", {}))
        for r in paper_chunks
    ]

    if reqs["needs_auc"]:
        has_headline = any(ev["has_headline_auc"] and not ev["is_method_only"] for ev in ev_list)
        if not has_headline:
            if any(ev["is_discussion_range"] for ev in ev_list):
                return False, "only discussion range (missing headline AUC)"
            if any(ev["is_method_only"] for ev in ev_list):
                return False, "only methodology (missing headline AUC)"
            return False, "missing headline AUC result"

    if reqs["needs_ci"] and not any(ev["has_ci_numeric"] for ev in ev_list):
        return False, "missing numeric confidence interval"

    if reqs["needs_diff"] and not any(ev["has_diff_value"] for ev in ev_list):
        return False, "missing numeric difference"

    if not (reqs["needs_auc"] or reqs["needs_ci"] or reqs["needs_diff"]):
        if not any(has_numeric_evidence(r.get("content", "")) for r in paper_chunks):
            return False, "missing numerical evidence"

    return True, ""


def validate_evidence_completeness(question, selected_results, target_papers):
    """
    Validate that every target paper supplies the actual required evidence type
    (e.g. headline point-estimate AUC rather than range discussions or margins).
    """
    reqs = _question_requirements(question)

    if not target_papers:
        if reqs["needs_metric"] and selected_results:
            ok, reason = _paper_evidence_status(selected_results, reqs)
            return ok, [], ([] if ok else [f"corpus: {reason}"])
        return True, [], []

    missing_papers = []
    reasons = []

    for paper in target_papers:
        paper_chunks = [
            r for r in selected_results
            if r.get("metadata", {}).get("source_file") == paper
        ]
        ok, reason = _paper_evidence_status(paper_chunks, reqs)
        if not ok:
            missing_papers.append(paper)
            reasons.append(f"{paper}: {reason}")

    return len(missing_papers) == 0, missing_papers, reasons


def _balance_paper_selection(candidates, target_papers, top_k, reqs=None):
    """
    Select top_k results while guaranteeing balanced representation across
    target papers (preferring chunks that satisfy headline evidence requirements).
    """
    if not target_papers or len(target_papers) < 2:
        return candidates[:top_k]

    selected = []
    selected_ids = set()
    min_per_paper = max(1, min(2, top_k // len(target_papers)))

    for paper in target_papers:
        paper_hits = [
            r for r in candidates
            if r.get("metadata", {}).get("source_file") == paper
            and r["chunk_id"] not in selected_ids
        ]
        if reqs and reqs.get("needs_metric"):
            paper_hits.sort(
                key=lambda r: (
                    _chunk_satisfies_requirements(r, reqs),
                    classify_evidence_type(r.get("content", ""), r.get("metadata", {})).get("has_headline_auc", False),
                    r.get("reranker_score", 0.0),
                ),
                reverse=True,
            )
        for best in paper_hits[:min_per_paper]:
            if len(selected) >= top_k:
                break
            selected.append(best)
            selected_ids.add(best["chunk_id"])

    for r in candidates:
        if len(selected) >= top_k:
            break
        if r["chunk_id"] not in selected_ids:
            selected.append(r)
            selected_ids.add(r["chunk_id"])

    # Round-robin interleave up to min_per_paper top chunks per target paper
    # so comparative top-5 slices stay balanced (e.g., 2 vs 2 instead of 4 vs 1).
    by_paper = {}
    for paper in target_papers:
        paper_sel = [
            r for r in selected
            if r.get("metadata", {}).get("source_file") == paper
        ]
        paper_sel.sort(key=lambda x: x.get("reranker_score", 0.0), reverse=True)
        by_paper[paper] = paper_sel

    lead = []
    lead_ids = set()
    for wave in range(min_per_paper):
        wave_hits = []
        for paper in target_papers:
            paper_sel = by_paper.get(paper, [])
            if wave < len(paper_sel):
                hit = paper_sel[wave]
                if hit["chunk_id"] not in lead_ids:
                    wave_hits.append(hit)
                    lead_ids.add(hit["chunk_id"])
        wave_hits.sort(key=lambda x: x.get("reranker_score", 0.0), reverse=True)
        lead.extend(wave_hits)

    rest = [r for r in selected if r["chunk_id"] not in lead_ids]
    rest.sort(key=lambda x: x.get("reranker_score", 0.0), reverse=True)
    return (lead + rest)[:top_k]


def ensure_complete_evidence(
    question,
    model,
    index,
    bm25,
    chunks,
    reranker,
    reranked_results,
    target_papers,
    top_k=FINAL_TOP_K,
):
    """
    Validate evidence completeness across target papers. If any paper lacks the
    required evidence type (e.g. headline point-estimate AUC, numeric CI, or
    reported difference), run a targeted fallback pass searching Results/abstract
    passages of that paper and replace the weakest non-headline chunk from it.
    """
    reqs = _question_requirements(question)
    selected = _balance_paper_selection(
        reranked_results, target_papers, top_k, reqs=reqs
    )
    is_complete, missing_papers, reasons = validate_evidence_completeness(
        question, selected, target_papers
    )

    if is_complete:
        return selected, {
            "complete": True,
            "fallback_triggered": False,
            "reasons": [],
        }

    clean_q = _strip_paper_aliases(question)
    fallback_parts = ["Results overall performance abstract"]
    if reqs["needs_auc"]:
        fallback_parts.append("AUC")
    if reqs["needs_ci"]:
        fallback_parts.append("95% CI")
    if reqs["needs_diff"]:
        fallback_parts.append("difference")
    fallback_query = f"{' '.join(fallback_parts)} {clean_q}"

    existing_ids = {r["chunk_id"] for r in selected}
    updated = list(selected)

    papers_to_retry = missing_papers if missing_papers else get_indexed_papers(chunks)
    for paper in papers_to_retry:
        paper_existing = [
            r for r in updated
            if r.get("metadata", {}).get("source_file") == paper
        ]
        _, reason = _paper_evidence_status(paper_existing, reqs)

        # 1. Targeted expanded hybrid search on this paper
        extra_hits = hybrid_search_for_paper(
            fallback_query,
            model,
            index,
            bm25,
            chunks,
            source_file=paper,
            semantic_top_k=max(SEMANTIC_TOP_K, 24),
            bm25_top_k=max(BM25_TOP_K, 24),
            rrf_top_k=24,
        )

        # 2. Filter strictly to chunks matching the missing evidence role;
        #    if hybrid pool missed them, scan all chunks in this paper directly.
        def _matches_gap(item):
            ev = classify_evidence_type(item.get("content", ""), item.get("metadata", {}))
            if "headline AUC" in reason:
                return ev["has_headline_auc"] and not ev["is_method_only"]
            if "confidence interval" in reason:
                return ev["has_ci_numeric"]
            if "difference" in reason:
                return ev["has_diff_value"]
            return _chunk_satisfies_requirements(item, reqs)

        qualifying = [
            h for h in extra_hits
            if h["chunk_id"] not in existing_ids and _matches_gap(h)
        ]

        if not qualifying:
            for ch in chunks:
                if (
                    ch.get("metadata", {}).get("source_file") == paper
                    and ch["chunk_id"] not in existing_ids
                    and _matches_gap(ch)
                ):
                    qualifying.append({
                        "chunk_id": ch["chunk_id"],
                        "content": ch["content"],
                        "metadata": ch.get("metadata", {}),
                        "retrieval_method": "evidence_scan",
                    })

        if not qualifying:
            continue

        # Rerank qualifying evidence chunks and prefer Results/abstract passages
        reranked_extra = rerank_results(
            fallback_query,
            qualifying,
            reranker,
            top_k=len(qualifying),
            max_candidates=len(qualifying),
            prioritize_numerical=True,
        )
        reranked_extra.sort(
            key=lambda r: (
                classify_evidence_type(r.get("content", ""), r.get("metadata", {})).get("is_results_or_abstract", False),
                classify_evidence_type(r.get("content", ""), r.get("metadata", {})).get("has_ci_numeric", False) if reqs["needs_ci"] else False,
                classify_evidence_type(r.get("content", ""), r.get("metadata", {})).get("has_diff_value", False) if reqs["needs_diff"] else False,
                r.get("reranker_score", 0.0),
            ),
            reverse=True,
        )

        best_extra = reranked_extra[0]
        best_extra["retrieval_method"] = f"{best_extra.get('retrieval_method', 'hybrid')}+fallback"

        # Prefer replacing the weakest non-headline/method/range chunk from the same paper
        replaceable = [
            (i, r) for i, r in enumerate(updated)
            if r.get("metadata", {}).get("source_file") == paper
            and not _chunk_satisfies_requirements(r, reqs)
        ]
        if len(updated) >= top_k and replaceable:
            drop_idx, _ = min(replaceable, key=lambda pair: pair[1].get("reranker_score", 0.0))
            removed = updated.pop(drop_idx)
            existing_ids.discard(removed["chunk_id"])
        elif len(updated) >= top_k:
            # Replace overall lowest-scoring chunk only if it doesn't leave a paper empty
            drop_idx = min(
                range(len(updated)),
                key=lambda i: updated[i].get("reranker_score", 0.0),
            )
            removed = updated.pop(drop_idx)
            existing_ids.discard(removed["chunk_id"])

        updated.append(best_extra)
        existing_ids.add(best_extra["chunk_id"])

    updated = _balance_paper_selection(updated, target_papers, top_k, reqs=reqs)
    still_complete, remaining_missing, remaining_reasons = validate_evidence_completeness(
        question, updated, target_papers
    )

    return updated[:top_k], {
        "complete": still_complete,
        "fallback_triggered": True,
        "initial_reasons": reasons,
        "reasons": remaining_reasons,
        "recovered": still_complete,
        "missing_papers": remaining_missing,
    }


# ==================================================
# COMPLETE RETRIEVAL PIPELINE
# ==================================================

def retrieve(question, model, index, bm25, chunks):

    # First, check for an exact dataset match.
    table_result = retrieve_dataset_table(
        question,
        chunks
    )

    # Then perform hybrid retrieval.
    hybrid_results = hybrid_search(
        question,
        model,
        index,
        bm25,
        chunks
    )

    combined_results = []

    # Give exact dataset matches priority.
    if table_result is not None:
        combined_results.append(table_result)

    # Avoid duplicate chunks.
    existing_ids = {
        result["chunk_id"]
        for result in combined_results
    }

    for result in hybrid_results:

        if result["chunk_id"] not in existing_ids:

            combined_results.append(result)

            existing_ids.add(result["chunk_id"])

    return combined_results

# ==================================================
# 6. TABLE-AWARE RETRIEVAL
# ==================================================

def retrieve_dataset_table(question, chunks):

    dataset_id = identify_dataset(question)

    if dataset_id is None:
        return None

    for chunk in chunks:

        metadata = chunk["metadata"]

        if (
            metadata.get("content_type") == "table_row"
            and metadata.get("dataset", "").upper() == dataset_id
        ):

            return {
                "score": None,
                "chunk_id": chunk["chunk_id"],
                "content": chunk["content"],
                "metadata": metadata,
                "retrieval_method": "exact_dataset_metadata"
            }

    return None

# ==================================================
# 8. DISPLAY RESULTS
# ==================================================


# ==================================================
# DISPLAY RESULTS
# ==================================================

def display_results(question, results):

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    for rank, result in enumerate(results, start=1):

        print(f"\nRANK: {rank}")

        # Display the appropriate score
        if "rrf_score" in result:
            print(
                "RRF SCORE:",
                round(result["rrf_score"], 6)
            )

            print(
                "SOURCE RANKS:",
                result.get("source_ranks", {})
            )
        if "reranker_score" in result:
            print(
                "RERANKER SCORE:",
                round(result["reranker_score"], 4)
            )

        elif result.get("score") is not None:
            print(
                "SCORE:",
                round(result["score"], 4)
            )

        print("CHUNK ID:", result["chunk_id"])

        metadata = result.get("metadata", {})

        print("PAPER:", metadata.get("source_file", "N/A"))
        print("PAGE:", metadata.get("page", "N/A"))

        print(
            "CONTENT TYPE:",
            metadata.get("content_type", "N/A")
        )

        print(
            "RETRIEVAL METHOD:",
            result.get("retrieval_method", "N/A")
        )

        print("\nCONTENT:\n")
        print(result["content"])

        print("\n" + "-" * 70)

# ==================================================
# 9. MAIN
# ==================================================


def normalize_question(question):
    return " ".join(question.lower().split())


def display_sources(results):
    if not results:
        return
    print("\nSOURCES:")
    for rank, result in enumerate(results, start=1):
        metadata = result.get("metadata", {})
        source_file = metadata.get("source_file", "Unknown paper")
        page = metadata.get("page", "N/A")
        dataset = metadata.get("dataset")
        score = result.get("reranker_score")
        label = f"{source_file} | Page {page}"
        if dataset:
            label += f", Dataset {dataset}"
        extra = f"rerank={score:.4f}" if score is not None else result.get("retrieval_method", "N/A")
        if result.get("retrieval_method") == "exact_dataset_metadata":
            extra += ", exact match"
        print(f"  [{rank}] {label} | {result['chunk_id']} ({extra})")


def main():

    t_start = time.perf_counter()
    print("Loading retrieval components...", flush=True)

    t0 = time.perf_counter()
    index, chunks, model = load_components()
    t_core = time.perf_counter() - t0
    papers = get_indexed_papers(chunks)
    aliases = get_paper_aliases(chunks)
    print(f"FAISS + embedding model loaded in {t_core:.2f}s ({len(chunks)} chunks across {len(papers)} paper(s)).")
    for paper in sorted(papers, key=lambda p: int(aliases[p].split()[-1])):
        print(f"  {aliases[paper]}: {paper}")

    t0 = time.perf_counter()
    bm25 = build_bm25_index(chunks)
    t_bm25 = time.perf_counter() - t0
    print(f"BM25 index built in {t_bm25:.3f}s.")

    t0 = time.perf_counter()
    print(f"Loading Cross-Encoder ({RERANKER_MODEL_NAME})...", flush=True)
    reranker = load_reranker(RERANKER_MODEL_NAME)
    t_ce = time.perf_counter() - t0
    print(f"Cross-Encoder loaded once in {t_ce:.2f}s.")

    gemini_client = get_gemini_client()
    print(f"Gemini client ready (model: {GEMINI_MODEL_NAME}).")
    print(f"Total startup time: {time.perf_counter() - t_start:.2f}s")

    print("\nHybrid research assistant ready!")
    print(f"Pipeline: FAISS({SEMANTIC_TOP_K}) + BM25({BM25_TOP_K}) -> RRF({RRF_TOP_K}) -> Cross-Encoder({RERANK_CANDIDATES}->{FINAL_TOP_K}) -> Gemini (streaming)")
    print("Commands: 'clear' to clear answer cache, 'exit' to stop.")

    answer_cache = {}

    while True:

        question = input("\nEnter your research question: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        if question.lower() == "clear":
            answer_cache.clear()
            print("Answer cache cleared.")
            continue

        cache_key = normalize_question(question)
        if cache_key in answer_cache:
            cached = answer_cache[cache_key]
            print("\n" + "=" * 70)
            print("RESEARCH ASSISTANT ANSWER (CACHED)")
            print("=" * 70)
            print(cached["answer"])
            display_sources(cached["results"])
            print("\n[TIMING] Cache hit: 0.000s")
            print("=" * 70)
            continue

        t_query_start = time.perf_counter()

        # Step 1: Comparison-aware hybrid retrieval
        t0 = time.perf_counter()
        target_papers, is_comparison = resolve_target_papers(question, chunks)
        retrieved_results = retrieve(
            question, model, index, bm25, chunks
        )
        t_retrieve = time.perf_counter() - t0

        # Step 2: Cross-Encoder reranking + numerical evidence prioritisation
        t0 = time.perf_counter()
        reranked_candidates = rerank_results(
            question,
            retrieved_results,
            reranker,
            top_k=max(FINAL_TOP_K, len(retrieved_results)),
            max_candidates=RERANK_CANDIDATES,
            prioritize_numerical=True,
        )
        # Step 3: Evidence completeness validation (with targeted fallback)
        reranked_results, validation = ensure_complete_evidence(
            question=question,
            model=model,
            index=index,
            bm25=bm25,
            chunks=chunks,
            reranker=reranker,
            reranked_results=reranked_candidates,
            target_papers=target_papers,
            top_k=FINAL_TOP_K,
        )
        t_rerank = time.perf_counter() - t0

        # Step 3: Stream answer using Gemini
        print("\n" + "=" * 70)
        print("RESEARCH ASSISTANT ANSWER")
        print("=" * 70)

        t_gen_start = time.perf_counter()
        first_token_time = None
        answer_chunks = []

        try:
            paper_aliases = get_paper_aliases(chunks)
            for text_delta in stream_answer(
                question,
                reranked_results,
                client=gemini_client,
                paper_aliases=paper_aliases,
            ):
                if first_token_time is None:
                    first_token_time = time.perf_counter() - t_gen_start
                print(text_delta, end="", flush=True)
                answer_chunks.append(text_delta)
            print()
        except Exception as exc:
            print(f"\n[ERROR] Gemini request failed: {type(exc).__name__}: {exc}")
            print("=" * 70)
            continue

        t_generate = time.perf_counter() - t_gen_start
        t_total = time.perf_counter() - t_query_start
        answer = "".join(answer_chunks)

        if answer.strip():
            answer_cache[cache_key] = {
                "answer": answer,
                "results": reranked_results,
            }

        display_sources(reranked_results)
        if validation.get("fallback_triggered"):
            print(
                f"[VALIDATION] Fallback retrieval ran "
                f"(reasons={validation.get('initial_reasons')}, "
                f"complete_after={validation.get('complete')})"
            )
        ttft_str = f"{first_token_time:.2f}s" if first_token_time is not None else "N/A"
        print(
            f"\n[TIMING] Retrieval: {t_retrieve:.3f}s | "
            f"Rerank ({min(len(retrieved_results), RERANK_CANDIDATES)}->{len(reranked_results)}): {t_rerank:.3f}s | "
            f"Gemini TTFT: {ttft_str} | Gemini total: {t_generate:.2f}s | "
            f"Total: {t_total:.2f}s"
        )
        print("=" * 70)


if __name__ == "__main__":
    main()
