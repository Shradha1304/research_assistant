"""
ResearchLens 4-Dimension Evaluation Framework.

Evaluates the complete system offline against a manually verified gold-standard
dataset (data/eval/gold_standard.json):
  A. Retrieval quality   (Recall@5, Recall@10, Precision@5, MRR, Source Isolation)
  B. Extraction quality  (Field P/R, Numeric Acc, Evidence Attribution, Unit/Entity Acc)
  C. Comparison quality  (Comparability Acc, Metric-Role Acc, False Comparability Rate, Conflict Acc)
  D. Research gap quality (Unsupported Gap Rate, Overclaim Detection, Traceability, Observation vs Hypothesis)

Saves structured JSON output to data/eval/latest_eval_report.json.
"""

import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bm25_search import build_bm25_index
from comparability import assess_metric_comparability, assess_sample_size_comparability, detect_within_paper_conflicts
from comparison_schema import NormalizedMetric, NormalizedSampleSize
from extract_profile import load_all_profiles, validate_profile_grounding
from gap_reporter import run_gap_analysis
from gap_schema import GapFinding
from gap_validator import validate_gaps
from metric_normalizer import normalize_metric_name, normalize_sample_size
from paper_schema import CORE_PROFILE_FIELDS, EvidenceRef, PaperProfile, SourcedField
from reranker import load_reranker, rerank_results
from search import (
    RERANK_CANDIDATES,
    ensure_complete_evidence,
    load_components,
    resolve_target_papers,
    retrieve,
)

PROJECT_ROOT = SRC_DIR.parent
DEFAULT_GOLD_PATH = PROJECT_ROOT / "data" / "eval" / "gold_standard.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "eval" / "latest_eval_report.json"


def _dec_eq(a: str, b: str) -> bool:
    try:
        return Decimal(str(a).replace(",", "")).normalize() == Decimal(str(b).replace(",", "")).normalize()
    except InvalidOperation:
        return str(a).strip() == str(b).strip()


# ==================================================
# A. RETRIEVAL QUALITY
# ==================================================

def evaluate_retrieval(cases):
    index, chunks, emb_model = load_components()
    bm25 = build_bm25_index(chunks)
    reranker = load_reranker()

    recalls_5, recalls_10, precs_5, norm_precs_5, hits_5, mrrs = [], [], [], [], [], []
    iso_hits, iso_total = 0, 0
    details = []

    for case in cases:
        q = case["question"]
        relevant = set(case["relevant_chunk_ids"])
        expected_papers = set(case["expected_papers"])
        target_papers, _ = resolve_target_papers(q, chunks)

        retrieved = retrieve(q, emb_model, index, bm25, chunks)
        reranked_pool = rerank_results(
            q,
            retrieved,
            reranker,
            top_k=max(10, len(retrieved)),
            max_candidates=max(RERANK_CANDIDATES, len(retrieved)),
            prioritize_numerical=True,
        )
        top_10, _ = ensure_complete_evidence(
            question=q,
            model=emb_model,
            index=index,
            bm25=bm25,
            chunks=chunks,
            reranker=reranker,
            reranked_results=reranked_pool,
            target_papers=target_papers,
            top_k=10,
        )
        top_5 = top_10[:5]

        ids_5 = [r["chunk_id"] for r in top_5]
        ids_10 = [r["chunk_id"] for r in top_10]

        r5 = len(relevant & set(ids_5)) / len(relevant) if relevant else 1.0
        r10 = len(relevant & set(ids_10)) / len(relevant) if relevant else 1.0
        p5 = len(relevant & set(ids_5)) / len(ids_5) if ids_5 else 0.0
        max_possible_p5 = min(len(ids_5), len(relevant)) if ids_5 else 0
        norm_p5 = (len(relevant & set(ids_5)) / max_possible_p5) if max_possible_p5 else 1.0
        h5 = 1.0 if (relevant & set(ids_5)) else 0.0

        rr = 0.0
        for rank, cid in enumerate(ids_10, start=1):
            if cid in relevant:
                rr = 1.0 / rank
                break

        recalls_5.append(r5)
        recalls_10.append(r10)
        precs_5.append(p5)
        norm_precs_5.append(norm_p5)
        hits_5.append(h5)
        mrrs.append(rr)

        got_papers_5 = {r.get("metadata", {}).get("source_file", "Unknown") for r in top_5}
        if case.get("must_isolate"):
            iso_total += 1
            iso_ok = got_papers_5 == expected_papers
            if iso_ok:
                iso_hits += 1
        else:
            iso_ok = expected_papers.issubset(got_papers_5)

        details.append({
            "id": case["id"],
            "recall@5": round(r5, 3),
            "recall@10": round(r10, 3),
            "precision@5": round(p5, 3),
            "norm_precision@5": round(norm_p5, 3),
            "hit@5": round(h5, 3),
            "mrr": round(rr, 3),
            "source_ok": iso_ok,
        })

    n = max(len(cases), 1)
    return {
        "cases": len(cases),
        "recall_at_5": round(sum(recalls_5) / n, 3),
        "recall_at_10": round(sum(recalls_10) / n, 3),
        "precision_at_5": round(sum(precs_5) / n, 3),
        "normalized_precision_at_5": round(sum(norm_precs_5) / n, 3),
        "hit_at_5": round(sum(hits_5) / n, 3),
        "mrr": round(sum(mrrs) / n, 3),
        "source_isolation_accuracy": round(iso_hits / iso_total, 3) if iso_total else 1.0,
        "details": details,
    }


# ==================================================
# B. EXTRACTION QUALITY
# ==================================================

def evaluate_extraction(gold_entries):
    profiles = {p.source_file: p for p in load_all_profiles()}
    tp = fp = fn = 0
    num_hits = num_total = 0
    ev_hits = ev_total = 0
    unit_hits = unit_total = 0
    details = []

    for gold in gold_entries:
        src = gold["source_file"]
        prof = profiles.get(src)
        if prof is None:
            details.append({"source_file": src, "status": "missing_profile"})
            fn += len(gold["expected_reported_fields"])
            continue

        expected_fields = set(gold["expected_reported_fields"])
        for fname in CORE_PROFILE_FIELDS:
            field = getattr(prof, fname)
            is_rep = field.status == "reported" and bool(field.value)
            if fname in expected_fields and is_rep:
                tp += 1
            elif fname in expected_fields and not is_rep:
                fn += 1
            elif fname not in expected_fields and is_rep:
                fp += 1

            if is_rep:
                ev_total += 1
                if field.evidence:
                    ev_hits += 1

        # Sample size numeric & entity accuracy
        ns = normalize_sample_size(prof)
        num_total += 1
        if ns.numeric_value == gold["expected_sample_size_number"]:
            num_hits += 1

        unit_total += 1
        # Passes only if counted_entity matches gold AND no value-vs-quote conflict
        if (
            ns.counted_entity == gold["expected_sample_size_entity_in_quote"]
            and not ns.entity_conflict
        ):
            unit_hits += 1

        # Expected metric numeric & evidence attribution checks
        for em in gold["expected_metrics"]:
            num_total += 1
            ev_total += 1
            matched = None
            for m in prof.headline_results:
                cname = normalize_metric_name(m.metric_name, m.role)
                if cname == em["canonical_name"] and m.role == em["role"] and _dec_eq(m.value, em["value"]):
                    matched = m
                    break
            if matched is not None:
                num_hits += 1
                if matched.evidence and any(e.page == em["page"] for e in matched.evidence):
                    ev_hits += 1

        details.append({
            "source_file": src,
            "field_coverage": prof.field_coverage,
            "evidence_coverage": prof.evidence_coverage,
            "extraction_accuracy": prof.extraction_accuracy,
            "sample_size_entity_ok": (
                ns.counted_entity == gold["expected_sample_size_entity_in_quote"]
                and not ns.entity_conflict
            ),
            "review_flags": len(prof.review_flags),
        })

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "field_precision": round(precision, 3),
        "field_recall": round(recall, 3),
        "numeric_extraction_accuracy": round(num_hits / num_total, 3) if num_total else 0.0,
        "evidence_attribution_accuracy": round(ev_hits / ev_total, 3) if ev_total else 0.0,
        "unit_entity_accuracy": round(unit_hits / unit_total, 3) if unit_total else 0.0,
        "details": details,
    }


# ==================================================
# C. COMPARISON QUALITY
# ==================================================

def evaluate_comparison(cases):
    cmp_hits = cmp_total = 0
    incomp_total = false_comp = 0
    details = []

    for case in cases:
        cmp_total += 1
        expected = case["expected_status"]
        ci_overlap_val = None

        if case["type"] == "sample_size":
            sizes = [
                NormalizedSampleSize(status="reported", **s)
                for s in case["sizes"]
            ]
            got, _ = assess_sample_size_comparability(sizes)
        else:
            metrics = []
            for m in case["metrics"]:
                quote = m.get("quote")
                ev = [EvidenceRef(chunk_id=f"{m['paper_id']}_c", page=4, quote=quote)] if quote else []
                clean_m = {k: v for k, v in m.items() if k != "quote"}
                metrics.append(NormalizedMetric(evidence=ev, **clean_m))

            profiles_map = {}
            for pid in {m.paper_id for m in metrics}:
                st_val = case.get("study_types", {}).get(pid)
                ds_val = case.get("datasets", {}).get(pid)
                profiles_map[pid] = PaperProfile(
                    paper_id=pid,
                    source_file=f"{pid}.pdf",
                    study_type=SourcedField(value=st_val, status="reported") if st_val else SourcedField(),
                    dataset=SourcedField(value=ds_val, status="reported") if ds_val else SourcedField(),
                )
            got, _, _, ci_overlap_val = assess_metric_comparability(metrics, profiles_map)

        ok = got == expected
        if "expect_ci_overlap" in case:
            ok = ok and (ci_overlap_val == case["expect_ci_overlap"])
        if ok:
            cmp_hits += 1

        if expected == "not_directly_comparable":
            incomp_total += 1
            if got in {"directly_comparable", "partially_comparable"}:
                false_comp += 1

        details.append({"id": case["id"], "expected": expected, "got": got, "ok": ok})

    # Metric-role normalization accuracy
    role_tests = [
        ("AUC", "headline", "AUC"),
        ("Area under the ROC curve", "headline", "AUC"),
        ("AUROC", "training", "AUC"),
        ("AUC difference", "difference", "AUC_difference"),
        ("Sensitivity", "headline", "Sensitivity"),
        ("Specificity", "comparator", "Specificity"),
    ]
    role_hits = sum(
        1 for raw, role, exp in role_tests
        if normalize_metric_name(raw, role) == exp
    )

    # Conflict detection accuracy (distinct_roles vs potential_conflict)
    wp_notes = detect_within_paper_conflicts([
        NormalizedMetric(paper_id="a", source_file="a.pdf", raw_metric_name="AUC", canonical_name="AUC", role="training", subject="ANN", raw_value="0.81", numeric_value=0.81, unit="score", evidence_strength="strong"),
        NormalizedMetric(paper_id="a", source_file="a.pdf", raw_metric_name="AUC", canonical_name="AUC", role="external_test", subject="ANN", raw_value="0.79", numeric_value=0.79, unit="score", evidence_strength="strong"),
        NormalizedMetric(paper_id="b", source_file="b.pdf", raw_metric_name="AUC", canonical_name="AUC", role="headline", subject="AI", raw_value="0.84", numeric_value=0.84, unit="score", evidence_strength="strong"),
        NormalizedMetric(paper_id="b", source_file="b.pdf", raw_metric_name="AUC", canonical_name="AUC", role="headline", subject="AI", raw_value="0.78", numeric_value=0.78, unit="score", evidence_strength="strong"),
    ])
    wp_map = {n.source_file: n.classification for n in wp_notes}
    conflict_hits = int(wp_map.get("a.pdf") == "distinct_roles") + int(wp_map.get("b.pdf") == "potential_conflict")

    return {
        "comparability_classification_accuracy": round(cmp_hits / cmp_total, 3) if cmp_total else 0.0,
        "metric_role_classification_accuracy": round(role_hits / len(role_tests), 3),
        "false_comparability_rate": round(false_comp / incomp_total, 3) if incomp_total else 0.0,
        "conflict_detection_accuracy": round(conflict_hits / 2, 3),
        "details": details,
    }


# ==================================================
# D. RESEARCH GAP QUALITY
# ==================================================

def evaluate_gaps(overclaim_cases):
    profiles = load_all_profiles()
    report = run_gap_analysis(profiles)

    sci_findings = report.findings
    observed = [f for f in sci_findings if f.level == "observed_gap"]
    hypotheses = [f for f in sci_findings if f.level == "research_hypothesis"]

    # Unsupported gap rate: observed_gap items without evidence
    unsupported_obs = sum(1 for f in observed if not f.evidence)
    unsupported_rate = unsupported_obs / len(observed) if observed else 0.0

    # Evidence traceability: fraction of observed+potential findings with >=1 evidence ref
    non_hyp = [f for f in sci_findings if f.level != "research_hypothesis"]
    traceable = sum(1 for f in non_hyp if f.evidence)
    traceability = traceable / len(non_hyp) if non_hyp else 1.0

    # Observation vs hypothesis distinction accuracy:
    # Hypotheses must carry supporting_gap_ids and low confidence;
    # data-quality items must NOT appear inside scientific findings.
    dq_leaked = sum(1 for f in sci_findings if f.category == "evidence_quality")
    hyp_linked = sum(1 for h in hypotheses if h.supporting_gap_ids and h.confidence == "low")
    distinction_checks = len(hypotheses) + 1
    distinction_hits = hyp_linked + int(dq_leaked == 0)
    distinction_acc = distinction_hits / distinction_checks if distinction_checks else 1.0

    # Overclaim detection accuracy on controlled cases
    oc_hits = 0
    for idx, oc in enumerate(overclaim_cases):
        cand = GapFinding(
            gap_id=f"OC-{idx}",
            category="evaluation_setting",
            level="observed_gap",
            title="Test",
            description=oc["text"],
            affected_papers=[profiles[0].source_file] if profiles else [],
            evidence=[EvidenceRef(chunk_id="c1", page=1, quote="x")],
        )
        res = validate_gaps([cand], profiles)[0]
        flagged = res.validation_status == "needs_review"
        if flagged == oc["expect_flagged"]:
            oc_hits += 1

    return {
        "scientific_findings": len(sci_findings),
        "data_quality_issues_separated": len(report.data_quality_issues),
        "unsupported_gap_rate": round(unsupported_rate, 3),
        "overclaim_detection_accuracy": round(oc_hits / len(overclaim_cases), 3) if overclaim_cases else 1.0,
        "evidence_traceability": round(traceability, 3),
        "observation_vs_hypothesis_accuracy": round(distinction_acc, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Run ResearchLens 4-dimension evaluation suite.")
    parser.add_argument("--gold", default=str(DEFAULT_GOLD_PATH), help="Path to gold-standard JSON.")
    parser.add_argument("--save", default=str(DEFAULT_OUTPUT_PATH), help="Path to save JSON report.")
    args = parser.parse_args()

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))

    print("Running A. Retrieval quality...", flush=True)
    ret = evaluate_retrieval(gold["retrieval_cases"])
    print("Running B. Extraction quality...", flush=True)
    ext = evaluate_extraction(gold["extraction_gold"])
    print("Running C. Comparison quality...", flush=True)
    cmp_res = evaluate_comparison(gold["comparison_cases"])
    print("Running D. Research gap quality...", flush=True)
    gap = evaluate_gaps(gold["overclaim_cases"])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gold_dataset_version": gold.get("dataset_version", "1.0"),
        "retrieval_quality": ret,
        "extraction_quality": ext,
        "comparison_quality": cmp_res,
        "gap_quality": gap,
    }

    out_path = Path(args.save)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 68)
    print("RESEARCHLENS 4-DIMENSION EVALUATION SCORECARD")
    print("=" * 68)
    print("\nA. Retrieval Quality")
    print(f"   Recall@5: {ret['recall_at_5']:.3f} | Recall@10: {ret['recall_at_10']:.3f} | Hit@5: {ret['hit_at_5']:.3f}")
    print(f"   Prec@5:   {ret['precision_at_5']:.3f} | NormP@5:   {ret['normalized_precision_at_5']:.3f} | MRR:   {ret['mrr']:.3f}")
    print(f"   Source Isolation Acc: {ret['source_isolation_accuracy']:.3f}")

    print("\nB. Extraction Quality")
    print(f"   Field Precision: {ext['field_precision']:.3f} | Field Recall: {ext['field_recall']:.3f}")
    print(f"   Numeric Acc:     {ext['numeric_extraction_accuracy']:.3f} | Evidence Attr Acc: {ext['evidence_attribution_accuracy']:.3f} | Unit/Entity Acc: {ext['unit_entity_accuracy']:.3f}")

    print("\nC. Comparison Quality")
    print(f"   Comparability Acc: {cmp_res['comparability_classification_accuracy']:.3f} | Metric-Role Acc: {cmp_res['metric_role_classification_accuracy']:.3f}")
    print(f"   False Comp. Rate:  {cmp_res['false_comparability_rate']:.3f} | Conflict Detect Acc: {cmp_res['conflict_detection_accuracy']:.3f}")

    print("\nD. Research Gap Quality")
    print(f"   Unsupported Gap Rate: {gap['unsupported_gap_rate']:.3f} | Overclaim Detect Acc: {gap['overclaim_detection_accuracy']:.3f}")
    print(f"   Evidence Traceability: {gap['evidence_traceability']:.3f} | Obs vs Hyp Acc: {gap['observation_vs_hypothesis_accuracy']:.3f}")
    print(f"   (Scientific findings: {gap['scientific_findings']} | Data-quality issues separated: {gap['data_quality_issues_separated']})")
    print(f"\nSaved full evaluation report to: {out_path}")


if __name__ == "__main__":
    main()
