"""
Lean Pydantic v2 schema for structured, evidence-traceable research paper profiles.

Every extracted field carries a reporting status and links back to exact
chunk IDs, page numbers, and verbatim supporting quotes in the corpus.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0-lean"

FieldStatus = Literal["reported", "not_reported", "unclear"]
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
    evidence: List[EvidenceRef] = Field(default_factory=list)


class HeadlineMetric(BaseModel):
    """Structured quantitative result tagged with its analytical role."""

    metric_name: str = Field(..., description="Normalized metric name, e.g. AUC, Sensitivity, Specificity.")
    role: MetricRole = "headline"
    subject: str = Field(..., description="What/whom the metric evaluates, e.g. AI system, 101 radiologists.")
    value: str = Field(..., description="Reported value or range, e.g. 0.840 or 0.769-0.907.")
    ci: Optional[str] = Field(default=None, description="Confidence interval if reported, e.g. 95% CI = 0.820 to 0.860.")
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

    # Provenance & automated QA metadata
    schema_version: str = SCHEMA_VERSION
    extraction_model: str = ""
    extracted_at: str = ""
    completeness_score: float = 0.0
    missing_fields: List[str] = Field(default_factory=list)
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
