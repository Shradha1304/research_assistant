"""
Structured Pydantic v2 schema for formal cross-paper comparison reports.

Reuses EvidenceRef, EvidenceStrength, FieldStatus, and MetricRole directly
from frozen paper_schema.py (v1.1-lean) so there is a single source of truth.
"""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from paper_schema import EvidenceRef, EvidenceStrength, FieldStatus, MetricRole

COMPARISON_SCHEMA_VERSION = "1.0"

ComparabilityStatus = Literal[
    "directly_comparable",
    "partially_comparable",
    "not_directly_comparable",
    "insufficient_evidence",
]


class PaperReference(BaseModel):
    """Summary reference and separate quality measures for each compared paper."""

    paper_id: str
    source_file: str
    title: Optional[str] = None
    year: Optional[str] = None
    field_coverage: float = 0.0
    evidence_coverage: float = 0.0
    extraction_accuracy: float = 0.0
    strength_counts: Dict[str, int] = Field(default_factory=dict)
    review_flags: List[str] = Field(default_factory=list)


class NormalizedSampleSize(BaseModel):
    """Parsed sample size exposing counted entity and value-vs-quote conflicts."""

    paper_id: str
    source_file: str
    raw_value: Optional[str] = None
    numeric_value: Optional[int] = None
    counted_entity: Optional[str] = None
    quote_entity: Optional[str] = None
    entity_conflict: bool = False
    status: FieldStatus = "not_reported"
    evidence_strength: EvidenceStrength = "unverified"
    evidence: List[EvidenceRef] = Field(default_factory=list)


class NormalizedMetric(BaseModel):
    """Typed quantitative metric standardized for formal comparability checks."""

    paper_id: str
    source_file: str
    raw_metric_name: str
    canonical_name: str
    role: MetricRole = "headline"
    subject: str
    cohort: Optional[str] = None
    raw_value: str
    numeric_value: Optional[float] = None
    range_low: Optional[float] = None
    range_high: Optional[float] = None
    ci_raw: Optional[str] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    ci_level: Optional[float] = None
    unit: str = "unknown"
    evaluation_context: str = ""
    evidence_strength: EvidenceStrength = "unverified"
    evidence: List[EvidenceRef] = Field(default_factory=list)


class FieldComparisonRow(BaseModel):
    """Side-by-side comparison for one study characteristic with comparability state."""

    field_name: str
    label: str
    values_by_paper: Dict[str, Optional[str]] = Field(default_factory=dict)
    statuses_by_paper: Dict[str, FieldStatus] = Field(default_factory=dict)
    strengths_by_paper: Dict[str, EvidenceStrength] = Field(default_factory=dict)
    comparability: ComparabilityStatus = "insufficient_evidence"
    reasons: List[str] = Field(default_factory=list)
    evidence_by_paper: Dict[str, List[EvidenceRef]] = Field(default_factory=dict)


class MetricComparison(BaseModel):
    """Comparison of a normalized metric group across papers."""

    metric_name: str
    role_scope: str
    entries: List[NormalizedMetric] = Field(default_factory=list)
    comparability: ComparabilityStatus = "insufficient_evidence"
    ci_overlap: Optional[bool] = None
    reasons: List[str] = Field(default_factory=list)
    delta_note: Optional[str] = None


class WithinPaperMetricNote(BaseModel):
    """Tracks distinct or conflicting values reported for the same metric within one paper."""

    source_file: str
    metric_name: str
    classification: Literal["distinct_roles", "distinct_cohorts", "potential_conflict"]
    entries: List[NormalizedMetric] = Field(default_factory=list)
    note: str


class ComparisonReport(BaseModel):
    """Complete structured output from the Cross-Paper Comparison Engine."""

    schema_version: str = COMPARISON_SCHEMA_VERSION
    generated_at: str
    papers: List[PaperReference] = Field(default_factory=list)
    sample_sizes: List[NormalizedSampleSize] = Field(default_factory=list)
    sample_size_comparison: FieldComparisonRow
    study_characteristics: List[FieldComparisonRow] = Field(default_factory=list)
    metric_comparisons: List[MetricComparison] = Field(default_factory=list)
    within_paper_notes: List[WithinPaperMetricNote] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    review_flags: List[str] = Field(default_factory=list)
