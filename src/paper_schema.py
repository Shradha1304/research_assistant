"""
Lean Pydantic v2 schema for structured, evidence-traceable research paper profiles.

Separates three distinct quality measures to avoid misleading single-number
completeness scores:
  - field_coverage: fraction of required fields reported or explicitly marked not_reported
  - evidence_coverage: fraction of reported items with verified chunk/page/quote links
  - extraction_accuracy: fraction of reported items passing strict quote-level grounding
                         (exact quote match + numeric values verified inside the quote itself)
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.2-lean"

FieldStatus = Literal["reported", "not_reported", "unclear"]
EvidenceStrength = Literal["strong", "moderate", "interpretive", "unverified"]
MetricRole = Literal[
    "headline",
    "comparator",
    "subgroup",
    "range",
    "training",
    "external_test",
    "difference",
]


class EvidenceRef(BaseModel):
    """Pointer to an exact chunk in the vector corpus supporting a claim."""

    chunk_id: str
    page: int
    quote: str = Field(..., description="Short verbatim excerpt supporting the value.")


class SourcedField(BaseModel):
    """Wrapper ensuring every extracted value distinguishes reported vs missing."""

    value: Optional[str] = None
    status: FieldStatus = "not_reported"
    evidence_strength: EvidenceStrength = "unverified"
    evidence: List[EvidenceRef] = Field(default_factory=list)


class HeadlineMetric(BaseModel):
    """Structured quantitative result tagged with its analytical role."""

    metric_name: str = Field(..., description="Normalized metric name, e.g. AUC, Sensitivity, Specificity.")
    role: MetricRole = "headline"
    subject: str = Field(..., description="What/whom the metric evaluates, e.g. AI system, 101 radiologists.")
    cohort: Optional[str] = Field(
        default=None,
        description="Specific cohort, dataset, or country evaluated, e.g. UK test set, US enriched dataset, BCDR.",
    )
    value: str = Field(..., description="Reported value or range, e.g. 0.840 or 0.769-0.907.")
    ci: Optional[str] = Field(default=None, description="Confidence interval if reported, e.g. 95% CI = 0.820 to 0.860.")
    evidence_strength: EvidenceStrength = "unverified"
    evidence: List[EvidenceRef] = Field(default_factory=list)


class PaperProfile(BaseModel):
    """Lean structured research profile for cross-paper comparison."""

    paper_id: str
    source_file: str

    title: SourcedField = Field(default_factory=SourcedField)
    year: SourcedField = Field(default_factory=SourcedField)
    research_domain: SourcedField = Field(default_factory=SourcedField)
    study_type: SourcedField = Field(default_factory=SourcedField)
    dataset: SourcedField = Field(default_factory=SourcedField)
    sample_size: SourcedField = Field(default_factory=SourcedField)
    models: SourcedField = Field(default_factory=SourcedField)
    evaluation_metrics: SourcedField = Field(default_factory=SourcedField)
    headline_results: List[HeadlineMetric] = Field(default_factory=list)
    key_finding: SourcedField = Field(default_factory=SourcedField)
    limitations: SourcedField = Field(default_factory=SourcedField)

    # Provenance & three separate quality measures
    schema_version: str = SCHEMA_VERSION
    extraction_model: str = ""
    extracted_at: str = ""
    field_coverage: float = 0.0
    evidence_coverage: float = 0.0
    extraction_accuracy: float = 0.0
    missing_fields: List[str] = Field(default_factory=list)
    unclear_fields: List[str] = Field(default_factory=list)
    strength_counts: dict = Field(
        default_factory=lambda: {"strong": 0, "moderate": 0, "interpretive": 0, "unverified": 0},
        description="Distribution of evidence-strength labels, tracked separately from numeric quality scores.",
    )
    review_flags: List[str] = Field(default_factory=list)


CORE_PROFILE_FIELDS = (
    "title",
    "year",
    "research_domain",
    "study_type",
    "dataset",
    "sample_size",
    "models",
    "evaluation_metrics",
    "key_finding",
    "limitations",
)
