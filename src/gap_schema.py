"""
Structured Pydantic v2 schema for evidence-grounded Research Gap Analysis.

Distinguishes three epistemic levels so limited uploaded papers never produce
overconfident claims about the wider literature:
  - observed_gap: directly missing/underrepresented inside the analyzed papers
  - potential_gap: pattern suggesting an area worth further investigation
  - research_hypothesis: proposed research direction requiring literature review
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

from paper_schema import EvidenceRef

GAP_SCHEMA_VERSION = "1.0"

GapLevel = Literal[
    "observed_gap",
    "potential_gap",
    "research_hypothesis",
]

GapCategory = Literal[
    "evaluation_setting",
    "external_validation",
    "reporting_consistency",
    "sample_population",
    "metric_coverage",
    "evidence_quality",
    "other",
]

ValidationStatus = Literal[
    "supported",
    "weakly_supported",
    "needs_review",
]

ConfidenceLevel = Literal["low", "medium", "high"]


class GapFinding(BaseModel):
    """Single validated gap observation, potential gap, or research hypothesis."""

    gap_id: str
    category: GapCategory
    level: GapLevel
    title: str
    description: str
    affected_papers: List[str] = Field(default_factory=list)
    evidence: List[EvidenceRef] = Field(default_factory=list)
    supporting_gap_ids: List[str] = Field(
        default_factory=list,
        description="For research_hypothesis entries, links to the observations motivating it.",
    )
    validation_status: ValidationStatus = "needs_review"
    validation_notes: List[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = "low"
    suggested_direction: Optional[str] = None


class GapAnalysisReport(BaseModel):
    """Structured output from the Research Gap Analysis pipeline."""

    schema_version: str = GAP_SCHEMA_VERSION
    generated_at: str
    papers_analyzed: List[str] = Field(default_factory=list)
    scope_disclaimer: str = (
        "Findings below are derived strictly from the analyzed paper profiles and "
        "comparisons. They highlight observations and hypotheses within this sample, "
        "NOT established gaps in the wider scientific literature."
    )
    findings: List[GapFinding] = Field(
        default_factory=list,
        description="Scientific observations, potential gaps, and research hypotheses only.",
    )
    data_quality_issues: List[GapFinding] = Field(
        default_factory=list,
        description="Input profile/QA issues tracked separately from scientific research gaps.",
    )
    observed_count: int = 0
    potential_count: int = 0
    hypothesis_count: int = 0
    data_quality_count: int = 0
