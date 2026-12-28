"""
Research Gap Analysis Reporter & Orchestrator.

Coordinates detect_gaps -> validate_gaps -> GapAnalysisReport, saves JSON to
data/comparisons/latest_gap_report.json, and renders Markdown / DataFrames.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import List, Optional

import pandas as pd

from comparison_engine import compare_papers
from comparison_schema import ComparisonReport
from extract_profile import load_all_profiles
from gap_detector import detect_gaps
from gap_schema import GapAnalysisReport
from gap_validator import validate_gaps
from paper_schema import PaperProfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GAP_REPORT_PATH = PROJECT_ROOT / "data" / "comparisons" / "latest_gap_report.json"


def run_gap_analysis(
    profiles: List[PaperProfile],
    comparison: Optional[ComparisonReport] = None,
    save_path: Optional[Path] = None,
) -> GapAnalysisReport:
    """Run full gap detection + validation pipeline across 2+ paper profiles."""
    if len(profiles) < 2:
        raise ValueError("At least two PaperProfile objects are required for gap analysis.")

    active_comparison = comparison or compare_papers(profiles)
    raw_findings = detect_gaps(profiles, active_comparison)
    validated = validate_gaps(raw_findings, profiles)

    # Separate input data-quality issues from scientific research gaps
    scientific_findings = [f for f in validated if f.category != "evidence_quality"]
    data_quality_issues = [f for f in validated if f.category == "evidence_quality"]

    report = GapAnalysisReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        papers_analyzed=sorted(p.source_file for p in profiles),
        findings=scientific_findings,
        data_quality_issues=data_quality_issues,
        observed_count=sum(1 for f in scientific_findings if f.level == "observed_gap"),
        potential_count=sum(1 for f in scientific_findings if f.level == "potential_gap"),
        hypothesis_count=sum(1 for f in scientific_findings if f.level == "research_hypothesis"),
        data_quality_count=len(data_quality_issues),
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(
            json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return report


def gap_report_to_dataframe(report: GapAnalysisReport) -> pd.DataFrame:
    """Flatten GapAnalysisReport into a concise pandas DataFrame."""
    return pd.DataFrame([
        {
            "ID": f.gap_id,
            "Level": f.level,
            "Category": f.category,
            "Title": f.title,
            "Validation": f.validation_status,
            "Confidence": f.confidence,
            "Papers": len(f.affected_papers),
            "Evidence Refs": len(f.evidence),
        }
        for f in report.findings
    ])


def format_gap_report_markdown(report: GapAnalysisReport) -> str:
    """Render a structured Markdown Research Gap Analysis report."""
    lines = [
        f"# Research Gap Analysis Report (v{report.schema_version})",
        f"_Generated: {report.generated_at}_",
        "",
        f"> **Scope note:** {report.scope_disclaimer}",
        "",
        f"**Analyzed papers ({len(report.papers_analyzed)}):** "
        + ", ".join(f"`{p}`" for p in report.papers_analyzed),
        f"**Scientific findings:** {report.observed_count} observed gap(s) · "
        f"{report.potential_count} potential gap(s) · "
        f"{report.hypothesis_count} research hypothesis(es)",
        f"**Input data-quality issues (tracked separately):** {report.data_quality_count}",
    ]

    sections = [
        ("observed_gap", "Observed Gaps (within analyzed papers)"),
        ("potential_gap", "Potential Gaps (patterns worth investigating)"),
        ("research_hypothesis", "Research Hypotheses (require broader literature review)"),
    ]

    for level_key, heading in sections:
        group = [f for f in report.findings if f.level == level_key]
        if not group:
            continue
        lines.extend(["", f"## {heading}"])
        for f in group:
            lines.append(
                f"\n### [{f.gap_id}] {f.title} "
                f"(`{f.category}`, validation=`{f.validation_status}`, confidence=`{f.confidence}`)"
            )
            lines.append(f"{f.description}")
            if f.supporting_gap_ids:
                lines.append(f"- **Motivated by:** {', '.join(f.supporting_gap_ids)}")
            if f.suggested_direction:
                lines.append(f"- **Suggested direction:** {f.suggested_direction}")
            if f.evidence:
                pages = ", ".join(sorted({str(e.page) for e in f.evidence}))
                lines.append(f"- **Evidence refs:** {len(f.evidence)} (pages: {pages})")

    if report.data_quality_issues:
        lines.extend(["", "## Input Data-Quality Issues (Not Scientific Gaps)"])
        for dq in report.data_quality_issues:
            lines.append(f"\n### [{dq.gap_id}] {dq.title} (`{dq.validation_status}`)")
            lines.append(dq.description)
            if dq.suggested_direction:
                lines.append(f"- **Action:** {dq.suggested_direction}")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Run Research Gap Analysis on saved paper profiles.")
    parser.add_argument("--save", default=str(DEFAULT_GAP_REPORT_PATH), help="Path to save gap report JSON.")
    args = parser.parse_args()

    profiles = load_all_profiles()
    if len(profiles) < 2:
        print(f"Found {len(profiles)} profile(s). Need at least 2 for gap analysis.")
        return

    report = run_gap_analysis(profiles, save_path=Path(args.save))
    print(format_gap_report_markdown(report))
    print(f"Saved JSON report to: {args.save}")


if __name__ == "__main__":
    main()
