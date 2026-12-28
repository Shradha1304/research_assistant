import re

from sentence_transformers import CrossEncoder

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

METRIC_QUESTION_PATTERNS = re.compile(
    r"\b("
    r"auc|auroc|roc|sensitivity|specificity|accuracy|precision|recall|f1|"
    r"confidence\s+intervals?|ci|differences?|p[\s-]*values?|odds\s+ratio|"
    r"hazard\s+ratio|how\s+many|number\s+of|counts?|percentages?|rates?|"
    r"scores?|values?|metrics?|results?|performance|distribution|"
    r"margin|workload|outperform"
    r")\b",
    re.IGNORECASE,
)

REQUESTED_METRIC_TERMS = {
    "auc": (r"\bauc\b|\barea under the roc\b", r"\bauc\b|\barea under the roc\b"),
    "ci": (r"\bconfidence\s+intervals?\b|\bci\b", r"\bconfidence\s+intervals?\b|\bci\b"),
    "difference": (r"\bdifferences?\b|\bdelta\b|\bcompared\b", r"\bdifferences?\b|\bhigher\b|\blower\b|\bnoninferior\b"),
    "sensitivity": (r"\bsensitivity\b", r"\bsensitivity\b"),
    "specificity": (r"\bspecificity\b", r"\bspecificity\b"),
    "accuracy": (r"\baccuracy\b", r"\baccuracy\b"),
    "radiologists": (r"\bradiologists?\b", r"\bradiologists?\b"),
    "training_cases": (r"\btraining\s+cases?\b", r"\btraining\s+cases?\b"),
}


def load_reranker(model_name=RERANKER_MODEL_NAME, max_length=512):
    """Load the Cross-Encoder model once, preferring the local cache."""
    try:
        return CrossEncoder(
            model_name, max_length=max_length, local_files_only=True
        )
    except OSError:
        return CrossEncoder(model_name, max_length=max_length)


def _strip_filenames(question: str) -> str:
    """Remove PDF filenames so tokens like 'accuracy' in a filename don't steer metric scoring."""
    return re.sub(r"\b[\w\-.]+\.pdf\b", " ", question or "", flags=re.IGNORECASE)


def is_metric_question(question: str) -> bool:
    """Return True when the question asks for quantitative metrics or results."""
    return bool(METRIC_QUESTION_PATTERNS.search(_strip_filenames(question)))


def _term_near_number(content_lower: str, term_regex: str, window: int = 60) -> bool:
    """Return True if a metric term appears within `window` chars of a numeric value."""
    num_re = re.compile(r"\b\d+(?:\.\d+)?%?")
    for match in re.finditer(term_regex, content_lower):
        start = max(0, match.start() - window)
        end = min(len(content_lower), match.end() + window)
        if num_re.search(content_lower[start:end]):
            return True
    return False


def _strip_citations_and_ci_label(text: str) -> str:
    """Remove reference numbers like '(36,43)' and boilerplate '95% CI' labels before counting numeric results."""
    cleaned = re.sub(r"\(\s*\d+(?:\s*,\s*\d+)*\s*\)", " ", text)
    cleaned = re.sub(r"\b95%\s*(?:confidence\s+intervals?|cis?)\b", " confidence interval ", cleaned, flags=re.IGNORECASE)
    return cleaned


def compute_numerical_evidence_bonus(
    question: str,
    content: str,
    content_type: str = "text",
) -> float:
    """
    Compute a bounded, metric-specific bonus prioritizing passages containing
    actual quantitative results matching the type of metric asked for.
    """
    if not is_metric_question(question) or not content:
        return 0.0

    q_lower = _strip_filenames(question).lower()
    cleaned = _strip_citations_and_ci_label(content)
    c_lower = cleaned.lower()

    asks_decimal_metric = bool(re.search(
        r"\b(?:auc|auroc|roc|confidence\s+intervals?|ci|sensitivity|specificity|"
        r"accuracy|precision|recall|f1|p[\s-]*values?|odds\s+ratio|hazard\s+ratio|"
        r"differences?)\b",
        q_lower,
    ))
    asks_count_metric = bool(re.search(
        r"\b(?:counts?|distribution|how\s+many|number\s+of|cohort|density)\b",
        q_lower,
    )) and not asks_decimal_metric

    decimals = set(re.findall(r"\b\d+\.\d+\b", cleaned))
    percentages = set(re.findall(r"\b\d+(?:\.\d+)?%", cleaned))
    non_year_ints = [
        m.group(1) for m in re.finditer(r"\b(\d{2,})\b", cleaned)
        if not (1900 <= int(m.group(1)) <= 2099)
    ]
    has_non_year_counts = bool(non_year_ints)

    # Penalize bare Figure captions with no decimal results on metric queries
    if re.match(r"^\s*figure\s+\d+\b", c_lower) and not decimals:
        return -1.5

    # Count / distribution mode: prioritize structured integer tables, NOT decimal AUC prose
    if asks_count_metric:
        bonus = 0.0
        if content_type == "table_row" and has_non_year_counts:
            bonus += 3.8
        elif has_non_year_counts and len(non_year_ints) >= 3:
            bonus += 0.9
        for term in ("matched control", "full control", "pathological", "density", "cohort"):
            if term in q_lower and term in c_lower:
                bonus += 0.8
        return round(min(bonus, 5.5), 4)

    if not decimals and not percentages and not has_non_year_counts:
        return 0.0

    bonus = 0.0

    # Reward distinct decimal metric results (e.g., 0.840, 0.814, 0.026)
    if decimals:
        bonus += min(len(decimals) * 0.5, 2.2)
    elif percentages:
        bonus += min(len(percentages) * 0.35, 0.7)
    elif has_non_year_counts:
        bonus += 0.3

    # Stronger bonus when requested metric terms appear right next to a DECIMAL/PERCENT result
    def _term_near_result(term_regex: str, window: int = 70) -> bool:
        result_re = re.compile(r"\b\d+\.\d+\b|\b\d+(?:\.\d+)?%")
        for match in re.finditer(term_regex, c_lower):
            start = max(0, match.start() - window)
            end = min(len(c_lower), match.end() + window)
            if result_re.search(c_lower[start:end]):
                return True
        return False

    metric_hits = 0.0
    for q_pat, c_pat in REQUESTED_METRIC_TERMS.values():
        if re.search(q_pat, q_lower) and _term_near_result(c_pat, window=70):
            metric_hits += 0.9
    bonus += min(metric_hits, 2.7)

    # Extra bump for explicit confidence interval numeric ranges (e.g., "0.820 to 0.860" or "0.82-0.87")
    if re.search(r"\bconfidence\s+intervals?\b|\bci\b", q_lower):
        if re.search(r"\b\d+\.\d+\s*(?:to|-)\s*\d+\.\d+\b", c_lower):
            bonus += 1.0

    # Slight bump for structured table rows containing numbers
    if content_type == "table_row" and (decimals or has_non_year_counts):
        bonus += 0.6

    # Distinguish headline Results point estimates from range-only discussions
    if re.search(r"\b(?:auc|auroc)\b", q_lower):
        is_range_discussion = bool(re.search(
            r"\bwide\s+range\b|\brang(?:e|ed|ing)\s+from\b|\bacross\s+datasets\b",
            c_lower,
        ))
        has_headline_ci = bool(re.search(
            r"\(\s*\d+\.\d+\s*,\s*(?:95%\s*ci|confidence\s+interval)",
            content,
            re.IGNORECASE,
        )) or bool(re.search(
            r"\b(?:overall\s+performance|results\b|in\s+conclusion)\b",
            c_lower,
        ))
        if has_headline_ci and decimals:
            bonus += 1.2
        elif is_range_discussion and not has_headline_ci and not re.search(
            r"\b(?:results|overall\s+performance|in\s+conclusion)\b", c_lower
        ):
            return -1.5

    return round(max(-1.5, min(bonus, 5.5)), 4)


def rerank_results(
    question,
    retrieved_results,
    reranker,
    top_k=5,
    max_candidates=12,
    batch_size=8,
    prioritize_numerical=True,
):
    """
    Rerank top candidate chunks using the Cross-Encoder plus an optional
    bounded numerical-evidence bonus for metric questions.

    Always preserves exact dataset metadata matches.
    """
    if not retrieved_results:
        return []

    exact_matches = [
        r for r in retrieved_results
        if r.get("retrieval_method") == "exact_dataset_metadata"
    ]
    other_candidates = [
        r for r in retrieved_results
        if r.get("retrieval_method") != "exact_dataset_metadata"
    ]

    remaining_slots = max(0, max_candidates - len(exact_matches))
    candidates = exact_matches + other_candidates[:remaining_slots]

    pairs = [
        (question, result["content"])
        for result in candidates
    ]

    scores = reranker.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )

    reranked_results = []
    for result, score in zip(candidates, scores):
        updated_result = result.copy()
        raw_score = float(score)
        num_bonus = (
            compute_numerical_evidence_bonus(
                question,
                result["content"],
                result.get("metadata", {}).get("content_type", "text"),
            )
            if prioritize_numerical
            else 0.0
        )
        updated_result["ce_raw_score"] = raw_score
        updated_result["numerical_bonus"] = num_bonus
        updated_result["reranker_score"] = raw_score + num_bonus
        reranked_results.append(updated_result)

    reranked_results.sort(
        key=lambda x: x["reranker_score"],
        reverse=True,
    )

    selected = reranked_results[:top_k]

    # Ensure exact dataset matches are never dropped from the final top_k
    selected_ids = {r["chunk_id"] for r in selected}
    missing_exact = [
        r for r in reranked_results
        if r.get("retrieval_method") == "exact_dataset_metadata"
        and r["chunk_id"] not in selected_ids
    ]
    if missing_exact:
        keep_count = max(0, top_k - len(missing_exact))
        selected = missing_exact + selected[:keep_count]

    return selected
