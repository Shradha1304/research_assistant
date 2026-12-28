"""
Metric and sample-size normalization utilities for cross-paper comparison.

Converts string-typed fields from frozen PaperProfile (v1.1-lean) into typed
NormalizedMetric and NormalizedSampleSize objects using exact Decimal parsing.
"""

from decimal import Decimal, InvalidOperation
import re
from typing import Optional, Tuple

from comparison_schema import NormalizedMetric, NormalizedSampleSize
from paper_schema import HeadlineMetric, PaperProfile

METRIC_NAME_ALIASES = [
    (re.compile(r"\bauc\s*(?:difference|diff|delta)\b", re.IGNORECASE), "AUC_difference"),
    (re.compile(r"\b(?:auc|auroc|area\s+under\s+the\s+(?:roc|receiver\s+operating\s+characteristic)\s+curve)\b", re.IGNORECASE), "AUC"),
    (re.compile(r"\bsensitivit(?:y|ies)\b|\btpr\b", re.IGNORECASE), "Sensitivity"),
    (re.compile(r"\bspecificit(?:y|ies)\b|\btnr\b", re.IGNORECASE), "Specificity"),
    (re.compile(r"\bprecision\b|\bppv\b", re.IGNORECASE), "Precision"),
    (re.compile(r"\bnpv\b", re.IGNORECASE), "NPV"),
    (re.compile(r"\baccuracy\b", re.IGNORECASE), "Accuracy"),
    (re.compile(r"\bf1[\s-]*score\b|\bf1\b", re.IGNORECASE), "F1"),
]

ENTITY_PATTERNS = {
    "examinations": re.compile(r"\b(?:examinations?|exams?|mammograms?|scans?)\b", re.IGNORECASE),
    "patients": re.compile(r"\b(?:patients?|women|subjects?|participants?|individuals?)\b", re.IGNORECASE),
    "images": re.compile(r"\b(?:images?|views?|slices?|patches?)\b", re.IGNORECASE),
    "cases": re.compile(r"\bcases?\b", re.IGNORECASE),
    "radiologists": re.compile(r"\b(?:radiologists?|readers?|clinicians?|physicians?)\b", re.IGNORECASE),
}


def _clean_text(text: Optional[str]) -> str:
    if not text:
        return ""
    t = text.replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*percent\b", r"\1%", t, flags=re.IGNORECASE)
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    return re.sub(r"\s+", " ", t).strip()


def _to_float(token: str) -> Optional[float]:
    try:
        return float(Decimal(token).normalize())
    except InvalidOperation:
        return None


def normalize_metric_name(raw_name: str, role: str = "") -> str:
    """Map variant scientific metric names onto canonical labels."""
    text = (raw_name or "").strip()
    if role == "difference" and re.search(r"\bauc\b", text, re.IGNORECASE):
        return "AUC_difference"
    for pattern, canonical in METRIC_NAME_ALIASES:
        if pattern.search(text):
            return canonical
    return text or "Unknown"


def normalize_metric_unit(raw_value: str, canonical_name: str, role: str) -> str:
    """Determine measurement unit without conflating ratios, percentages, or differences."""
    cleaned = _clean_text(raw_value)
    if "%" in cleaned:
        return "percent"
    if re.search(r"\bms\b|millisecond", cleaned, re.IGNORECASE):
        return "ms"
    if role == "difference" or canonical_name.endswith("_difference"):
        return "difference"
    if canonical_name in {"AUC", "Sensitivity", "Specificity", "Precision", "NPV", "Accuracy", "F1"}:
        val, r_low, _ = parse_value_or_range(cleaned)
        sample_num = val if val is not None else r_low
        if sample_num is not None and 0.0 <= sample_num <= 1.0:
            return "score"
        if sample_num is not None and 1.0 < sample_num <= 100.0:
            return "percent"
    return "unknown"


def parse_value_or_range(raw_value: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Parse either a point estimate (0.840) or a range (0.769-0.907 / 0.769 to 0.907)."""
    cleaned = _clean_text(raw_value)
    range_match = re.search(
        r"([+-]?\d+(?:\.\d+)?)\s*(?:to|-)\s*([+-]?\d+(?:\.\d+)?)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if range_match:
        low = _to_float(range_match.group(1))
        high = _to_float(range_match.group(2))
        if low is not None and high is not None:
            return None, min(low, high), max(low, high)

    num_match = re.search(r"[+-]?\d+(?:\.\d+)?", cleaned)
    if num_match:
        return _to_float(num_match.group(0)), None, None
    return None, None, None


def parse_ci(ci_text: Optional[str]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Parse CI level and numeric bounds from strings like '95% CI = 0.820 to 0.860'."""
    if not ci_text:
        return None, None, None
    cleaned = _clean_text(ci_text)

    level = None
    level_match = re.search(r"(\d{2,3}(?:\.\d+)?)%\s*(?:ci|confidence\s+interval)", cleaned, re.IGNORECASE)
    if level_match:
        level_val = _to_float(level_match.group(1))
        if level_val is not None:
            level = round(level_val / 100.0, 4)

    bounds_source = re.sub(
        r"\d{2,3}(?:\.\d+)?%\s*(?:ci|confidence\s+interval)\s*(?:=|:)?",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    range_match = re.search(
        r"([+-]?\d+(?:\.\d+)?)\s*(?:to|-|,)\s*([+-]?\d+(?:\.\d+)?)",
        bounds_source,
        flags=re.IGNORECASE,
    )
    if range_match:
        low = _to_float(range_match.group(1))
        high = _to_float(range_match.group(2))
        if low is not None and high is not None:
            return level, min(low, high), max(low, high)
    return level, None, None


def _extract_evaluation_context(metric: HeadlineMetric, profile: PaperProfile) -> str:
    """Build a concise evaluation-context summary from quote, study_type, and dataset."""
    parts = []
    if profile.study_type.value:
        parts.append(profile.study_type.value)
    quote_text = " ".join(ev.quote for ev in metric.evidence)
    for phrase, label in [
        (r"realistic\s+screening\s+population", "realistic screening population"),
        (r"external\s+test\s+cohort", "external test cohort"),
        (r"training\s+(?:data|accuracy|set)", "training data"),
        (r"enriched", "cancer-enriched dataset"),
        (r"multi-?reader|mrmc", "multi-reader multi-case"),
    ]:
        if re.search(phrase, quote_text, re.IGNORECASE) and label.lower() not in " ".join(parts).lower():
            parts.append(label)
    return "; ".join(parts) if parts else (profile.dataset.value or "")


def normalize_metric(metric: HeadlineMetric, profile: PaperProfile) -> NormalizedMetric:
    """Convert a frozen HeadlineMetric into a typed NormalizedMetric."""
    canonical = normalize_metric_name(metric.metric_name, metric.role)
    val, r_low, r_high = parse_value_or_range(metric.value)
    ci_level, ci_low, ci_high = parse_ci(metric.ci)
    unit = normalize_metric_unit(metric.value, canonical, metric.role)
    context = _extract_evaluation_context(metric, profile)

    return NormalizedMetric(
        paper_id=profile.paper_id,
        source_file=profile.source_file,
        raw_metric_name=metric.metric_name,
        canonical_name=canonical,
        role=metric.role,
        subject=metric.subject,
        cohort=metric.cohort,
        raw_value=metric.value,
        numeric_value=val,
        range_low=r_low,
        range_high=r_high,
        ci_raw=metric.ci,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
        unit=unit,
        evaluation_context=context,
        evidence_strength=metric.evidence_strength,
        evidence=list(metric.evidence),
    )


def _detect_primary_entity(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    for entity, pattern in ENTITY_PATTERNS.items():
        if pattern.search(text):
            return entity
    return None


def normalize_sample_size(profile: PaperProfile) -> NormalizedSampleSize:
    """Parse sample_size value and detect any counted-entity conflict vs its quote."""
    sf = profile.sample_size
    numeric_value = None
    if sf.value:
        match = re.search(r"\b(\d+)\b", _clean_text(sf.value))
        if match:
            numeric_value = int(match.group(1))

    counted_entity = _detect_primary_entity(sf.value)
    quote_text = " ".join(ev.quote for ev in sf.evidence)
    quote_entity = _detect_primary_entity(quote_text)
    entity_conflict = bool(
        counted_entity and quote_entity and counted_entity != quote_entity
    )

    return NormalizedSampleSize(
        paper_id=profile.paper_id,
        source_file=profile.source_file,
        raw_value=sf.value,
        numeric_value=numeric_value,
        counted_entity=counted_entity,
        quote_entity=quote_entity,
        entity_conflict=entity_conflict,
        status=sf.status,
        evidence_strength=sf.evidence_strength,
        evidence=list(sf.evidence),
    )
