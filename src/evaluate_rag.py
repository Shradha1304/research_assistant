"""
Multi-paper RAG evaluation script covering:
1. Source isolation
2. Cross-paper comparison (filenames + 'Paper 1' / 'Paper 2' aliases)
3. Citation accuracy (filename + page verified against retrieved chunks)
4. Auto-extracted table retrieval (numerical accuracy)
5. Retrieval diagnostic tests A, B, and C (checking '0.840' recall & fallback)
"""

import re
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bm25_search import build_bm25_index
from generator import generate_answer, get_client
from reranker import load_reranker, rerank_results
from search import (
    FINAL_TOP_K,
    RERANK_CANDIDATES,
    ensure_complete_evidence,
    get_paper_aliases,
    load_components,
    resolve_target_papers,
    retrieve,
)

PAPER_DL = "deep-learning-in-mammography-diagnostic-accuracy-of-a.pdf"
PAPER_SA = "standalone_ai_for_breast_cancer_detection_in_mamography.pdf"

TEST_CASES = [
    {
        "id": "A_paper2_direct",
        "category": "Direct Paper 2 AUC",
        "question": "What was the AUC reported in Paper 2?",
        "expected_papers": {PAPER_SA},
        "must_isolate": True,
        "expected_values": ["0.840"],
        "expect_table_chunk": False,
    },
    {
        "id": "B_compare_p1_p2",
        "category": "Comparison (Paper 1 vs Paper 2)",
        "question": "Compare the AUC values reported in Paper 1 and Paper 2.",
        "expected_papers": {PAPER_DL, PAPER_SA},
        "must_isolate": False,
        "expected_values": ["0.82", "0.840"],
        "expect_table_chunk": False,
    },
    {
        "id": "C_compare_ci_diff",
        "category": "Comparison (AUC + CI + Diff)",
        "question": (
            "What were the AUC values, confidence intervals and differences "
            "reported in both papers?"
        ),
        "expected_papers": {PAPER_DL, PAPER_SA},
        "must_isolate": False,
        "expected_values": ["0.840", "0.814", "0.026", "0.82"],
        "expect_table_chunk": False,
    },
    {
        "id": "1A_source_isolation_dl",
        "category": "Source Isolation (Paper 1)",
        "question": (
            "In deep-learning-in-mammography-diagnostic-accuracy-of-a.pdf, "
            "what was the breast density distribution (A, B, C, D) in the "
            "pathological cohort and the full control cohort?"
        ),
        "expected_papers": {PAPER_DL},
        "must_isolate": True,
        "expected_values": ["21", "59", "42", "101", "268", "203", "102"],
        "expect_table_chunk": True,
    },
    {
        "id": "1B_source_isolation_sa",
        "category": "Source Isolation (Paper 2)",
        "question": (
            "In standalone_ai_for_breast_cancer_detection_in_mamography.pdf, "
            "how many radiologists were compared to the AI system, and what "
            "overall AUC did the AI system achieve?"
        ),
        "expected_papers": {PAPER_SA},
        "must_isolate": True,
        "expected_values": ["101", "0.840"],
        "expect_table_chunk": False,
    },
    {
        "id": "2_cross_paper_comparison",
        "category": "Cross-Paper Comparison (Filenames)",
        "question": (
            "Compare the AUC performance results reported in both "
            "deep-learning-in-mammography-diagnostic-accuracy-of-a.pdf and "
            "standalone_ai_for_breast_cancer_detection_in_mamography.pdf."
        ),
        "expected_papers": {PAPER_DL, PAPER_SA},
        "must_isolate": False,
        "expected_values": ["0.82", "0.840"],
        "expect_table_chunk": False,
    },
    {
        "id": "4A_auto_table_ann",
        "category": "Auto Table Retrieval (Page 5)",
        "question": (
            "From the ANN model comparison table, what AUC and number of "
            "training cases are reported for Kallenberg et al and Sun et al?"
        ),
        "expected_papers": {PAPER_DL},
        "must_isolate": True,
        "expected_values": ["2244", "0.61", "840", "0.70"],
        "expect_table_chunk": True,
    },
    {
        "id": "4B_auto_table_density",
        "category": "Auto Table Retrieval (Page 4)",
        "question": (
            "What are the exact counts for breast density A, B, C, and D "
            "in the matched control cohort?"
        ),
        "expected_papers": {PAPER_DL},
        "must_isolate": True,
        "expected_values": ["22", "60", "41", "20"],
        "expect_table_chunk": True,
    },
]


def _normalize_digits(text):
    """Strip thousand-separator commas inside numbers (e.g. '2,244' -> '2244')."""
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def extract_citations(answer_text):
    """Find (filename, page_number) references in an answer string."""
    citations = []
    # Match explicit inline citations: filename.pdf ... Page/p./pp. N
    inline_pat = re.compile(
        r"([A-Za-z0-9_.\-]+\.pdf)[^.\n]{0,80}?(?:[Pp]ages?|\bpp?\.?)\s*(\d+)"
    )
    for m in inline_pat.finditer(answer_text):
        citations.append((m.group(1), int(m.group(2))))

    # Also track bullet sections headed by a filename, catching trailing "(Page N)" / "(p. N)"
    current_pdf = None
    pdf_pat = re.compile(r"([A-Za-z0-9_.\-]+\.pdf)")
    page_pat = re.compile(r"\((?:[Pp]ages?|\bpp?\.)\s*(\d+)")
    for line in answer_text.splitlines():
        if line.lstrip().startswith("*") or line.lstrip().startswith("-"):
            pdfs = pdf_pat.findall(line)
            if pdfs and (line.startswith("*") or line.startswith("-")):
                current_pdf = pdfs[0]
            if current_pdf and not pdfs:
                for pm in page_pat.finditer(line):
                    citations.append((current_pdf, int(pm.group(1))))
    return citations


def main():
    print("Loading pipeline components...", flush=True)
    index, chunks, emb_model = load_components()
    bm25 = build_bm25_index(chunks)
    reranker = load_reranker()
    client = get_client()

    print(f"Ready: {index.ntotal} vectors.\n", flush=True)

    summary = []
    for case in TEST_CASES:
        print("=" * 72)
        print(f"TEST: {case['id']} — {case['category']}")
        print(f"Q: {case['question']}")

        t0 = time.perf_counter()
        target_papers, _ = resolve_target_papers(case["question"], chunks)
        retrieved = retrieve(case["question"], emb_model, index, bm25, chunks)
        t_ret = time.perf_counter() - t0

        t0 = time.perf_counter()
        reranked_pool = rerank_results(
            case["question"],
            retrieved,
            reranker,
            top_k=max(FINAL_TOP_K, len(retrieved)),
            max_candidates=RERANK_CANDIDATES,
            prioritize_numerical=True,
        )
        reranked, validation = ensure_complete_evidence(
            question=case["question"],
            model=emb_model,
            index=index,
            bm25=bm25,
            chunks=chunks,
            reranker=reranker,
            reranked_results=reranked_pool,
            target_papers=target_papers,
            top_k=FINAL_TOP_K,
        )
        t_rerank = time.perf_counter() - t0

        t0 = time.perf_counter()
        answer = generate_answer(
            case["question"],
            reranked,
            client=client,
            paper_aliases=get_paper_aliases(chunks),
        )
        t_gen = time.perf_counter() - t0

        retrieved_papers = {
            r.get("metadata", {}).get("source_file", "Unknown")
            for r in reranked
        }
        retrieved_pairs = {
            (
                r.get("metadata", {}).get("source_file", "Unknown"),
                int(r.get("metadata", {}).get("page", -1)),
            )
            for r in reranked
            if str(r.get("metadata", {}).get("page", "")).isdigit()
        }
        has_table = any(
            r.get("metadata", {}).get("content_type") == "table_row"
            for r in reranked
        )

        if case["must_isolate"]:
            source_ok = retrieved_papers == case["expected_papers"]
        else:
            source_ok = case["expected_papers"].issubset(retrieved_papers)

        norm_answer = _normalize_digits(answer)
        missing_values = [
            v for v in case["expected_values"]
            if _normalize_digits(v) not in norm_answer
        ]
        values_ok = not missing_values

        citations = extract_citations(answer)
        invalid_citations = [c for c in citations if c not in retrieved_pairs]
        citation_ok = bool(citations) and not invalid_citations
        table_ok = (has_table if case["expect_table_chunk"] else True)

        print("\nRETRIEVED SOURCES:")
        for i, r in enumerate(reranked, start=1):
            m = r.get("metadata", {})
            print(
                f"  [{i}] {m.get('source_file')} | Page {m.get('page')} | "
                f"{m.get('content_type')} | ce={r.get('ce_raw_score', 0):.2f}"
                f"+num={r.get('numerical_bonus', 0):.2f}={r.get('reranker_score', 0):.2f} | "
                f"{r.get('chunk_id')}"
            )
        if validation.get("fallback_triggered"):
            print(f"  [FALLBACK] triggered={validation.get('initial_reasons')} -> complete={validation.get('complete')}")

        print(f"\nANSWER:\n{answer}\n")
        print(
            f"CHECKS: source_ok={source_ok} | values_ok={values_ok} (missing={missing_values}) | "
            f"table_ok={table_ok} | citation_ok={citation_ok} (invalid={invalid_citations})"
        )
        print(f"TIMING: ret={t_ret:.3f}s | rerank={t_rerank:.3f}s | gen={t_gen:.2f}s\n")

        summary.append({
            "id": case["id"],
            "source_ok": source_ok,
            "values_ok": values_ok,
            "table_ok": table_ok,
            "citation_ok": citation_ok,
            "fallback": validation.get("fallback_triggered", False),
            "latency": t_ret + t_rerank + t_gen,
        })

    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for row in summary:
        status = "PASS" if all([row["source_ok"], row["values_ok"], row["table_ok"], row["citation_ok"]]) else "PARTIAL/FAIL"
        fb = " [FB]" if row["fallback"] else ""
        print(
            f"  {row['id']:28s} {status:12s} "
            f"src={row['source_ok']} val={row['values_ok']} "
            f"tbl={row['table_ok']} cite={row['citation_ok']} "
            f"time={row['latency']:.2f}s{fb}"
        )


if __name__ == "__main__":
    main()
