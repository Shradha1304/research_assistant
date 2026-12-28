"""
Rule-based Research Gap Detector.

Identifies evidence-backed observations, potential gaps, and grounded research
hypotheses across structured PaperProfile objects and their ComparisonReport.
Deterministic and transparent — never declares gaps in the wider literature.
"""

import re
from typing import List

from comparison_schema import ComparisonReport
from gap_schema import GapFinding
from paper_schema import PaperProfile


def _collect_field_evidence(profiles: List[PaperProfile], field_names):
    refs = []
    for p in profiles:
        for fn in field_names:
            refs.extend(getattr(p, fn).evidence)
    return refs


def detect_gaps(
    profiles: List[PaperProfile],
    comparison: ComparisonReport,
) -> List[GapFinding]:
    """Generate candidate GapFinding objects from profiles and comparison results."""
    findings: List[GapFinding] = []
    paper_files = [p.source_file for p in profiles]
    counter = 1

    def _next_id(prefix="GAP"):
        nonlocal counter
        gid = f"{prefix}-{counter:02d}"
        counter += 1
        return gid

    # --------------------------------------------------
    # 1. Evaluation setting (retrospective vs prospective screening)
    # --------------------------------------------------
    retro_papers = [
        p for p in profiles
        if p.study_type.value and "retrospective" in p.study_type.value.lower()
        or (p.limitations.value and "retrospective" in p.limitations.value.lower())
    ]
    prospective_papers = [
        p for p in profiles
        if p.study_type.value
        and "prospective" in p.study_type.value.lower()
        and "retrospective" not in p.study_type.value.lower()
    ]
    if retro_papers and not prospective_papers:
        ev = _collect_field_evidence(retro_papers, ["study_type", "limitations"])
        findings.append(
            GapFinding(
                gap_id=_next_id("GAP"),
                category="evaluation_setting",
                level="observed_gap",
                title="Absence of prospective evaluation in analyzed papers",
                description=(
                    f"{'All ' if len(retro_papers) == len(profiles) else ''}"
                    f"{len(retro_papers)}/{len(profiles)} analyzed studies rely on "
                    "retrospective evaluations. Their findings do not establish how model "
                    "performance translates to prospective real-world clinical screening."
                ),
                affected_papers=[p.source_file for p in retro_papers],
                evidence=ev[:4],
                confidence="medium",
                suggested_direction=(
                    "Evaluate AI models prospectively in routine screening workflows "
                    "to measure real-world diagnostic impact and calibration."
                ),
            )
        )

    # --------------------------------------------------
    # 2. External validation coverage
    # --------------------------------------------------
    papers_with_external = {
        p.source_file
        for p in profiles
        if any(m.role == "external_test" for m in p.headline_results)
    }
    papers_without_external = [
        p for p in profiles if p.source_file not in papers_with_external
    ]
    if papers_without_external:
        ev = _collect_field_evidence(papers_without_external, ["dataset", "study_type"])
        findings.append(
            GapFinding(
                gap_id=_next_id("GAP"),
                category="external_validation",
                level="potential_gap",
                title="Inconsistent external-cohort validation reporting",
                description=(
                    f"{len(papers_without_external)}/{len(profiles)} analyzed paper(s) do not "
                    "have a separate typed `external_test` metric entry in their extracted "
                    "profile. Further verification is needed to assess cross-site generalizability."
                ),
                affected_papers=[p.source_file for p in papers_without_external],
                evidence=ev[:4],
                confidence="low",
                suggested_direction=(
                    "Report standardized external-validation results separately from "
                    "pooled, training, or reader-study metrics across independent populations."
                ),
            )
        )

    # --------------------------------------------------
    # 3. Reporting consistency (comparability barriers & overlapping CIs)
    # --------------------------------------------------
    incomp_items = []
    if comparison.sample_size_comparison.comparability in {
        "not_directly_comparable",
        "insufficient_evidence",
    }:
        incomp_items.append(
            f"sample_size (`{comparison.sample_size_comparison.comparability}`)"
        )
    for mc in comparison.metric_comparisons:
        if mc.comparability == "partially_comparable" and mc.reasons:
            incomp_items.append(f"{mc.metric_name} (`{mc.role_scope}`: {mc.comparability})")
        if mc.ci_overlap is True:
            incomp_items.append(f"{mc.metric_name} (`{mc.role_scope}`: overlapping CIs)")

    if incomp_items:
        ev = _collect_field_evidence(profiles, ["sample_size", "study_type"])
        findings.append(
            GapFinding(
                gap_id=_next_id("GAP"),
                category="reporting_consistency",
                level="observed_gap",
                title="Reporting and design inconsistencies hinder direct synthesis",
                description=(
                    "Differences in study design, counted units, or evaluation conditions "
                    "prevent direct comparison across the analyzed papers: "
                    + "; ".join(incomp_items) + "."
                ),
                affected_papers=paper_files,
                evidence=ev[:4],
                confidence="medium",
                suggested_direction=(
                    "Adopt a harmonized reporting checklist specifying unit counts "
                    "(patients vs examinations), population enrichment, CIs, and operating points."
                ),
            )
        )

    # --------------------------------------------------
    # 4. Metric coverage (Sensitivity / Specificity mentioned vs quantified)
    # --------------------------------------------------
    missing_quant_metrics = []
    for p in profiles:
        listed_text = (p.evaluation_metrics.value or "").lower()
        typed_names = {m.metric_name.lower() for m in p.headline_results}
        for target in ("sensitivity", "specificity"):
            if target in listed_text and not any(target in tn for tn in typed_names):
                missing_quant_metrics.append((p.source_file, target))

    if missing_quant_metrics:
        affected = sorted({pf for pf, _ in missing_quant_metrics})
        detail = ", ".join(f"{pf}: {m}" for pf, m in missing_quant_metrics)
        ev = _collect_field_evidence(
            [p for p in profiles if p.source_file in affected],
            ["evaluation_metrics"],
        )
        findings.append(
            GapFinding(
                gap_id=_next_id("GAP"),
                category="metric_coverage",
                level="observed_gap",
                title="Mentioned metrics lack structured operating-point results",
                description=(
                    "Some metrics are listed as evaluation metrics in the analyzed profiles "
                    f"but lack structured headline numerical entries with operating points: {detail}."
                ),
                affected_papers=affected,
                evidence=ev[:4],
                confidence="medium",
                suggested_direction=(
                    "Extract or report Sensitivity and Specificity alongside explicit "
                    "operating points/thresholds (e.g., BI-RADS cutoff or fixed specificity)."
                ),
            )
        )

    # --------------------------------------------------
    # 5. Population / subgroup coverage (lesion types, tumor characteristics, enrichment)
    # --------------------------------------------------
    subgroup_mentions = [
        p for p in profiles
        if p.limitations.value
        and re.search(r"lesion\s+type|tumor\s+characteristic|selection\s+bias|enriched", p.limitations.value, re.IGNORECASE)
    ]
    if subgroup_mentions:
        ev = _collect_field_evidence(subgroup_mentions, ["limitations"])
        findings.append(
            GapFinding(
                gap_id=_next_id("GAP"),
                category="sample_population",
                level="potential_gap",
                title="Limited subgroup and population-bias characterization",
                description=(
                    "Analyzed papers note constraints related to enriched case sets, "
                    "potential selection bias, or missing lesion-type/tumor-characteristic analyses."
                ),
                affected_papers=[p.source_file for p in subgroup_mentions],
                evidence=ev[:4],
                confidence="low",
                suggested_direction=(
                    "Stratify performance by breast density, lesion subtype, tumor stage, "
                    "and realistic non-enriched screening prevalence."
                ),
            )
        )

    # --------------------------------------------------
    # 6. Evidence-quality & verification gaps
    # --------------------------------------------------
    if comparison.review_flags:
        findings.append(
            GapFinding(
                gap_id=_next_id("GAP"),
                category="evidence_quality",
                level="observed_gap",
                title="Unverified profile fields require manual verification",
                description=(
                    f"{len(comparison.review_flags)} automated verification flag(s) were raised "
                    "across the extracted profiles (e.g., unit/entity conflict or quote mismatch): "
                    + "; ".join(comparison.review_flags[:3])
                ),
                affected_papers=paper_files,
                evidence=[],
                confidence="high",
                suggested_direction=(
                    "Review and correct flagged profile quotes/units before relying on "
                    "these fields in larger multi-paper syntheses."
                ),
            )
        )

    # --------------------------------------------------
    # 7. Grounded research hypothesis (explicitly linked to observations above!)
    # --------------------------------------------------
    motivating_ids = [
        f.gap_id for f in findings
        if f.category in {"evaluation_setting", "external_validation", "reporting_consistency"}
    ]
    if motivating_ids:
        findings.append(
            GapFinding(
                gap_id=_next_id("HYP"),
                category="evaluation_setting",
                level="research_hypothesis",
                title="Standardized multi-center prospective evaluation hypothesis",
                description=(
                    "Within the analyzed sample, heterogeneous retrospective designs and "
                    "reporting practices leave open whether reported diagnostic accuracy "
                    "generalizes uniformly across independent routine screening populations."
                ),
                affected_papers=paper_files,
                evidence=[],
                supporting_gap_ids=motivating_ids,
                confidence="low",
                suggested_direction=(
                    "Investigate generalizability of mammography AI across independent "
                    "prospective screening cohorts using a unified protocol reporting AUC, "
                    "confidence intervals, unit-explicit sample sizes, and matched operating points. "
                    "(Requires broader literature review to confirm whether this gap holds field-wide.)"
                ),
            )
        )

    return findings
