"""
Cross-Paper Comparison Engine.

Coordinates loading frozen PaperProfile objects (v1.1-lean), normalizing
metrics and sample sizes, formally assessing comparability, saving structured
JSON reports, and exporting pandas DataFrames / Markdown summaries.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from comparability import (
    assess_field_comparability,
    assess_metric_comparability,
    assess_sample_size_comparability,
    detect_within_paper_conflicts,
)
from comparison_schema import (
    ComparisonReport,
    FieldComparisonRow,
    MetricComparison,
    PaperReference,
)
from extract_profile import load_all_profiles
from metric_normalizer import normalize_metric, normalize_sample_size
from paper_schema import PaperProfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMPARISONS_DIR = PROJECT_ROOT / "data" / "comparisons"
DEFAULT_REPORT_PATH = COMPARISONS_DIR / "latest_comparison.json"

CHARACTERISTIC_FIELDS = (
    ("research_domain", "Research domain"),
    ("study_type", "Study type"),
    ("dataset", "Dataset"),
    ("models", "Models"),
    ("evaluation_metrics", "Evaluation metrics"),
    ("key_finding", "Key finding"),
    ("limitations", "Limitations"),
)


def _build_paper_reference(profile: PaperProfile) -> PaperReference:
    return PaperReference(
        paper_id=profile.paper_id,
        source_file=profile.source_file,
        title=profile.title.value,
        year=profile.year.value,
        field_coverage=profile.field_coverage,
        evidence_coverage=profile.evidence_coverage,
        extraction_accuracy=profile.extraction_accuracy,
        strength_counts=dict(profile.strength_counts),
        review_flags=list(profile.review_flags),
    )


def compare_papers(
    profiles: List[PaperProfile],
    save_path: Optional[Path] = None,
) -> ComparisonReport:
    """Build a formal, evidence-traceable ComparisonReport across 2+ papers."""
    if len(profiles) < 2:
        raise ValueError("At least two PaperProfile objects are required for comparison.")

    profiles = sorted(profiles, key=lambda p: p.source_file)
    profiles_by_id = {p.paper_id: p for p in profiles}
    paper_refs = [_build_paper_reference(p) for p in profiles]

    # 1. Sample size normalization & formal comparability check
    sample_sizes = [normalize_sample_size(p) for p in profiles]
    ss_status, ss_reasons = assess_sample_size_comparability(sample_sizes)
    sample_size_row = FieldComparisonRow(
        field_name="sample_size",
        label="Sample size",
        values_by_paper={p.source_file: p.sample_size.value for p in profiles},
        statuses_by_paper={p.source_file: p.sample_size.status for p in profiles},
        strengths_by_paper={p.source_file: p.sample_size.evidence_strength for p in profiles},
        comparability=ss_status,
        reasons=ss_reasons,
        evidence_by_paper={p.source_file: list(p.sample_size.evidence) for p in profiles},
    )

    # 2. Study characteristics side by side
    char_rows = []
    for fname, label in CHARACTERISTIC_FIELDS:
        status, reasons = assess_field_comparability(fname, profiles)
        char_rows.append(
            FieldComparisonRow(
                field_name=fname,
                label=label,
                values_by_paper={p.source_file: getattr(p, fname).value for p in profiles},
                statuses_by_paper={p.source_file: getattr(p, fname).status for p in profiles},
                strengths_by_paper={p.source_file: getattr(p, fname).evidence_strength for p in profiles},
                comparability=status,
                reasons=reasons,
                evidence_by_paper={p.source_file: list(getattr(p, fname).evidence) for p in profiles},
            )
        )

    # 3. Normalize all quantitative metrics and group by (canonical_name, role)
    all_normalized = []
    grouped_metrics = defaultdict(list)
    for p in profiles:
        for m in p.headline_results:
            nm = normalize_metric(m, p)
            all_normalized.append(nm)
            grouped_metrics[(nm.canonical_name, nm.role)].append(nm)

    within_paper_notes = detect_within_paper_conflicts(all_normalized)

    metric_comparisons = []
    for (metric_name, role), entries in sorted(grouped_metrics.items()):
        m_status, m_reasons, delta_note, ci_overlap = assess_metric_comparability(
            entries, profiles_by_id
        )
        metric_comparisons.append(
            MetricComparison(
                metric_name=metric_name,
                role_scope=role,
                entries=entries,
                comparability=m_status,
                ci_overlap=ci_overlap,
                reasons=m_reasons,
                delta_note=delta_note,
            )
        )

    # 4. Aggregate missing information & review flags clearly
    missing_info = []
    review_flags = []
    for p in profiles:
        if p.missing_fields:
            missing_info.append(f"{p.source_file}: missing {p.missing_fields}")
        if p.unclear_fields:
            missing_info.append(f"{p.source_file}: unclear {p.unclear_fields}")
        for fl in p.review_flags:
            review_flags.append(f"{p.source_file}: {fl}")

    for s in sample_sizes:
        if s.entity_conflict:
            review_flags.append(
                f"Sample size conflict in {s.source_file}: "
                f"value='{s.counted_entity}' vs quote='{s.quote_entity}'"
            )

    for wp in within_paper_notes:
        if wp.classification == "potential_conflict":
            review_flags.append(f"{wp.source_file} ({wp.metric_name}): {wp.note}")

    report = ComparisonReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        papers=paper_refs,
        sample_sizes=sample_sizes,
        sample_size_comparison=sample_size_row,
        study_characteristics=char_rows,
        metric_comparisons=metric_comparisons,
        within_paper_notes=within_paper_notes,
        missing_information=missing_info,
        review_flags=review_flags,
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(
            json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return report


def comparison_report_to_dataframes(report: ComparisonReport) -> Dict[str, pd.DataFrame]:
    """Convert ComparisonReport into pandas DataFrames for UI display / CSV export."""
    all_rows = [report.sample_size_comparison] + report.study_characteristics
    paper_files = [p.source_file for p in report.papers]

    study_records = []
    for row in all_rows:
        rec = {"Characteristic": row.label}
        for pf in paper_files:
            val = row.values_by_paper.get(pf)
            strength = row.strengths_by_paper.get(pf, "unverified")
            rec[pf] = f"{val} [{strength}]" if val else f"({row.statuses_by_paper.get(pf, 'not_reported')})"
        rec["Comparability"] = row.comparability
        rec["Reasons"] = "; ".join(row.reasons)
        study_records.append(rec)

    metric_records = []
    for mc in report.metric_comparisons:
        for entry in mc.entries:
            pages = ", ".join(str(e.page) for e in entry.evidence) if entry.evidence else "—"
            ci_str = entry.ci_raw or "—"
            metric_records.append({
                "Metric": mc.metric_name,
                "Role": mc.role_scope,
                "Paper": entry.source_file,
                "Subject": entry.subject,
                "Cohort": entry.cohort or "—",
                "Value": entry.raw_value,
                "Unit": entry.unit,
                "CI": ci_str,
                "Strength": entry.evidence_strength,
                "Group Comparability": mc.comparability,
                "Pages": pages,
            })

    return {
        "study_df": pd.DataFrame(study_records),
        "metrics_df": pd.DataFrame(metric_records),
    }


def format_report_markdown(report: ComparisonReport) -> str:
    """Render a clean, evidence-traceable Markdown report."""
    lines = [
        f"# Cross-Paper Comparison Report (v{report.schema_version})",
        f"_Generated: {report.generated_at}_",
        "",
        "## Papers & Profile Quality",
    ]
    for p in report.papers:
        lines.append(
            f"- **{p.source_file}** ({p.year or 'Year N/A'}) — "
            f"Field Cov: {int(p.field_coverage * 100)}%, "
            f"Evidence Cov: {int(p.evidence_coverage * 100)}%, "
            f"Quote Acc: {int(p.extraction_accuracy * 100)}%, "
            f"Strength: {p.strength_counts}"
        )

    lines.extend(["", "## Sample Size & Study Characteristics"])
    for row in [report.sample_size_comparison] + report.study_characteristics:
        lines.append(f"\n### {row.label} — `{row.comparability}`")
        for p in report.papers:
            pf = p.source_file
            val = row.values_by_paper.get(pf) or f"*{row.statuses_by_paper.get(pf)}*"
            pages = ", ".join(str(e.page) for e in row.evidence_by_paper.get(pf, []))
            pg_txt = f" (p. {pages})" if pages else ""
            lines.append(f"- **{pf}:** {val}{pg_txt} [`{row.strengths_by_paper.get(pf)}`]")
        for reason in row.reasons:
            lines.append(f"  - _Note:_ {reason}")

    lines.extend(["", "## Quantitative Metric Comparisons"])
    for mc in report.metric_comparisons:
        lines.append(f"\n### {mc.metric_name} (`role={mc.role_scope}`) — `{mc.comparability}`")
        for entry in mc.entries:
            pages = ", ".join(str(e.page) for e in entry.evidence)
            ci_txt = f" [{entry.ci_raw}]" if entry.ci_raw else ""
            lines.append(
                f"- **{entry.source_file}** ({entry.subject}): **{entry.raw_value}**{ci_txt} "
                f"(unit=`{entry.unit}`, strength=`{entry.evidence_strength}`, p. {pages or 'N/A'})"
            )
        if mc.delta_note:
            lines.append(f"  - **Span:** {mc.delta_note}")
        for reason in mc.reasons:
            lines.append(f"  - _Comparability:_ {reason}")

    if report.within_paper_notes:
        lines.extend(["", "## Within-Paper Metric Distinctions"])
        for wp in report.within_paper_notes:
            lines.append(
                f"- **{wp.source_file}** (`{wp.metric_name}`, `{wp.classification}`): {wp.note}"
            )

    if report.missing_information:
        lines.extend(["", "## Missing / Unclear Information"])
        lines.extend(f"- {item}" for item in report.missing_information)

    if report.review_flags:
        lines.extend(["", "## Review Flags"])
        lines.extend(f"- {flag}" for flag in report.review_flags)

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Run formal Cross-Paper Comparison Engine.")
    parser.add_argument("--save", default=str(DEFAULT_REPORT_PATH), help="Path to save comparison JSON report.")
    args = parser.parse_args()

    profiles = load_all_profiles()
    if len(profiles) < 2:
        print(f"Found {len(profiles)} profile(s). Need at least 2 to compare.")
        return

    report = compare_papers(profiles, save_path=Path(args.save))
    print(format_report_markdown(report))
    print(f"Saved JSON report to: {args.save}")


if __name__ == "__main__":
    main()
