"""
Formal rule-based comparability assessment for cross-paper comparison.

Enforces the core safeguard: never compare two values simply because both
papers contain a value for the same field. First determine whether the values
measure the same entity, unit, role, and compatible evaluation setting.
"""

import re
from typing import Dict, List, Optional, Tuple

from comparison_schema import (
    ComparabilityStatus,
    NormalizedMetric,
    NormalizedSampleSize,
)
from paper_schema import PaperProfile


def _study_context_signature(profile: PaperProfile) -> Dict[str, bool]:
    """Extract general methodological flags from a paper profile for comparability checks."""
    combined = " ".join(
        filter(None, [
            profile.study_type.value,
            profile.dataset.value,
            profile.limitations.value,
            profile.key_finding.value,
        ])
    ).lower()
    return {
        "mrmc": bool(re.search(r"multi-?reader|mrmc|reader\s+stud", combined)),
        "enriched": bool(re.search(r"enriched|laboratory\s+effect", combined)),
        "screening": bool(re.search(r"screening\s+population|screening\s+program", combined)),
        "prospective": bool(re.search(r"\bprospective\b", combined)) and not bool(
            re.search(r"lack\s+of\s+prospective|retrospective", combined)
        ),
        "retrospective": bool(re.search(r"\bretrospective\b", combined)),
        "multi_country": bool(re.search(r"countries|international|multi-?center|seven|four\s+vendors", combined)),
        "single_center": bool(re.search(r"single\s+(?:university\s+)?hospital|single[\s-]center", combined)),
        "dual_center": bool(re.search(r"dual[\s-]center|institutional.*bcdr", combined)),
    }


def assess_sample_size_comparability(
    sizes: List[NormalizedSampleSize],
) -> Tuple[ComparabilityStatus, List[str]]:
    """Formally assess whether sample sizes across papers can be compared."""
    reported = [s for s in sizes if s.status == "reported" and s.numeric_value is not None]
    if len(reported) < 2:
        return "insufficient_evidence", ["Fewer than two papers report a parsed numeric sample size."]

    reasons = []
    conflicts = [s for s in reported if s.entity_conflict]
    unverified = [s for s in reported if s.evidence_strength == "unverified"]
    for s in conflicts:
        reasons.append(
            f"{s.source_file}: extracted value states '{s.counted_entity}' "
            f"but cited quote refers to '{s.quote_entity}'."
        )
    for s in unverified:
        if s not in conflicts:
            reasons.append(f"{s.source_file}: sample size evidence is unverified.")

    entities = {s.counted_entity or "unknown" for s in reported}
    quote_entities = {s.quote_entity or "unknown" for s in reported}

    if "unknown" in entities and "unknown" in quote_entities:
        reasons.append("Counted unit/entity is missing from sample size descriptions.")
        return "insufficient_evidence", reasons

    if len(entities) > 1 or conflicts:
        if len(entities) > 1:
            reasons.append(
                f"Different counted entities across papers: {sorted(entities)}."
            )
        if conflicts and len(quote_entities) > 1:
            reasons.append(
                f"Underlying quoted entities also differ: {sorted(quote_entities)}."
            )
        return "not_directly_comparable", reasons

    if unverified:
        return "insufficient_evidence", reasons

    return "directly_comparable", [
        f"All reported sample sizes count the same verified entity: '{next(iter(entities))}'."
    ]


def assess_metric_comparability(
    metrics: List[NormalizedMetric],
    profiles_by_id: Dict[str, PaperProfile],
) -> Tuple[ComparabilityStatus, List[str], Optional[str]]:
    """
    Formally assess comparability for a group of NormalizedMetric entries.
    Returns (status, reasons, optional_delta_note).
    """
    distinct_papers = {m.paper_id for m in metrics}
    if len(distinct_papers) < 2:
        return (
            "insufficient_evidence",
            ["Metric is reported in fewer than two papers for this role."],
            None,
        )

    names = {m.canonical_name for m in metrics}
    if len(names) > 1:
        return (
            "not_directly_comparable",
            [f"Different metrics cannot be compared directly: {sorted(names)}."],
            None,
        )

    units = {m.unit for m in metrics}
    if "unknown" in units:
        return (
            "insufficient_evidence",
            ["Measurement unit could not be determined for one or more entries."],
            None,
        )
    if len(units) > 1:
        return (
            "not_directly_comparable",
            [f"Different measurement units: {sorted(units)}."],
            None,
        )

    roles = {m.role for m in metrics}
    if len(roles) > 1:
        return (
            "not_directly_comparable",
            [f"Different analytical roles mixed: {sorted(roles)}."],
            None,
        )

    if any(m.evidence_strength == "unverified" for m in metrics):
        return (
            "insufficient_evidence",
            ["One or more metric entries failed quote-level verification."],
            None,
        )

    reasons = []
    partial = False
    metric_name = next(iter(names))

    # Operating-point / threshold caution for Sensitivity & Specificity
    if metric_name in {"Sensitivity", "Specificity"}:
        partial = True
        reasons.append(
            f"{metric_name} depends on chosen operating point/decision threshold; "
            "verify matching threshold definitions before treating values as equivalent."
        )

    # Compare evaluation contexts from study design, dataset, and quote text
    sigs = [
        _study_context_signature(profiles_by_id[pid])
        for pid in sorted(distinct_papers)
        if pid in profiles_by_id
    ]
    if len(sigs) >= 2:
        if any(s["mrmc"] for s in sigs) and not all(s["mrmc"] for s in sigs):
            partial = True
            reasons.append("Study designs differ (MRMC reader study vs non-MRMC evaluation).")

        if any(s["enriched"] for s in sigs) and not all(s["enriched"] for s in sigs):
            partial = True
            reasons.append("Case-set enrichment differs (cancer-enriched reader set vs screening/non-enriched cohort).")

        if any(s["prospective"] for s in sigs) and any(s["retrospective"] for s in sigs):
            partial = True
            reasons.append("Study timing differs (prospective vs retrospective).")

        if any(s["multi_country"] for s in sigs) and any(
            s["single_center"] or s["dual_center"] for s in sigs
        ):
            partial = True
            reasons.append("Dataset breadth differs (multi-country/multi-vendor datasets vs institutional cohort).")

    # Compare distinct point-estimate contexts if present
    contexts = {m.evaluation_context for m in metrics if m.evaluation_context}
    if not partial and len(contexts) > 1:
        # Check if contexts are genuinely distinct beyond wording
        if any("training" in c.lower() for c in contexts) and any("external" in c.lower() for c in contexts):
            partial = True
            reasons.append("Evaluation splits differ (training vs external test).")

    # Compute descriptive numeric span ONLY for directly/partially comparable point estimates
    delta_note = None
    point_vals = [m.numeric_value for m in metrics if m.numeric_value is not None]
    if len(point_vals) == len(metrics) and len(point_vals) >= 2:
        span = max(point_vals) - min(point_vals)
        unit = next(iter(units))
        if partial:
            delta_note = (
                f"Descriptive spread: {min(point_vals):.3f} to {max(point_vals):.3f} "
                f"(Δ = {span:.3f} {unit}; interpret cautiously due to methodological differences)."
            )
        else:
            delta_note = (
                f"Point spread: {min(point_vals):.3f} to {max(point_vals):.3f} "
                f"(Δ = {span:.3f} {unit})."
            )

    if partial:
        return "partially_comparable", reasons, delta_note

    return (
        "directly_comparable",
        [f"Same metric ({metric_name}), role ({next(iter(roles))}), unit ({next(iter(units))}), and compatible study context."],
        delta_note,
    )


def assess_field_comparability(
    field_name: str,
    profiles: List[PaperProfile],
) -> Tuple[ComparabilityStatus, List[str]]:
    """Assess qualitative comparability for a non-numeric SourcedField."""
    fields = [getattr(p, field_name) for p in profiles]
    reported = [f for f in fields if f.status == "reported" and f.value]
    if len(reported) < 2:
        return "insufficient_evidence", [f"'{field_name}' is reported in fewer than two papers."]

    if any(f.evidence_strength == "unverified" for f in reported):
        return (
            "insufficient_evidence",
            [f"'{field_name}' has unverified evidence in at least one paper."],
        )

    if field_name in {"limitations", "key_finding"}:
        return (
            "partially_comparable",
            [f"'{field_name}' entries are interpretive summaries grounded in paper-specific contexts."],
        )

    if field_name == "research_domain":
        norm_vals = {re.sub(r"\s+", " ", f.value.lower()).strip() for f in reported}
        if len(norm_vals) == 1:
            return "directly_comparable", ["All papers address the exact same research domain."]
        return "partially_comparable", ["Research domains are related but worded/scoped differently."]

    if field_name == "study_type":
        norm_vals = {re.sub(r"\s+", " ", f.value.lower()).strip() for f in reported}
        if len(norm_vals) == 1:
            return "directly_comparable", ["Same study type reported across papers."]
        return "partially_comparable", ["Study designs differ; review methodological compatibility."]

    if field_name == "dataset":
        return "partially_comparable", ["Datasets differ across studies (sources, populations, vendors, or enrichment)."]

    if field_name == "models":
        return "partially_comparable", ["Evaluated models and comparators differ across studies."]

    if field_name == "evaluation_metrics":
        sets = [
            {m.strip().lower() for m in re.split(r"[,;]+", f.value) if m.strip()}
            for f in reported
        ]
        if sets and all(s == sets[0] for s in sets):
            return "directly_comparable", ["All papers report the same evaluation metrics."]
        return "partially_comparable", ["Metric definitions/lists partially overlap across papers."]

    return "partially_comparable", ["Qualitative field — review side by side with cited evidence."]
