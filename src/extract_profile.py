"""
Structured paper profile extractor with automated evidence grounding validation.

Selects high-signal chunks strictly from a single paper (abstract, dataset/tables,
methods, headline results, limitations), extracts a lean PaperProfile JSON via
Gemini, verifies every chunk_id/page/number against the source corpus, and saves
per-paper profiles to data/profiles/{paper_id}.json.
"""

import argparse
from datetime import datetime, timezone
import json
import re
from pathlib import Path

import pandas as pd

from generator import MODEL_NAME as DEFAULT_GEMINI_MODEL, REQUEST_TIMEOUT, get_client
from paper_schema import (
    CORE_PROFILE_FIELDS,
    EvidenceRef,
    HeadlineMetric,
    PaperProfile,
    SCHEMA_VERSION,
    SourcedField,
)
from search import classify_evidence_type

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "data" / "index" / "research_metadata.json"
PROFILES_DIR = PROJECT_ROOT / "data" / "profiles"

MAX_EXTRACTION_CHARS = 14000
MAX_EXTRACTION_CHUNKS = 18

EXTRACTION_SYSTEM_INSTRUCTION = """You extract structured research profiles from scientific paper chunks.
Rules:
1. Use ONLY the provided chunks. Never invent facts, numbers, authors, years, or limitations.
2. Output strictly valid JSON matching the exact schema below (no markdown fences, no extra prose, properly escape any quotes inside strings).
3. For every field: set "status" to "reported", "not_reported", or "unclear".
   If not reported, set "value": null and "evidence": [].
4. Every "evidence" entry MUST copy an exact "chunk_id" and integer "page" from the provided context,
   plus a short verbatim "quote" (<= 180 chars) copied from that chunk.
5. For "headline_results", tag each metric's "role" accurately:
   - "headline": overall primary model/system performance result (e.g. overall AUC 0.840)
   - "comparator": human/baseline comparator result (e.g. 101 radiologists 0.814)
   - "training": training-set performance
   - "external_test": external cohort test performance
   - "subgroup": density/subgroup result
   - "range": range across datasets (e.g. 0.769-0.907)
   - "difference": difference between model and comparator (e.g. 0.026)
   Do NOT label a range across datasets or a significance margin (e.g. 0.05) as "headline".
6. Keep string values concise and suitable for a side-by-side comparison table."""

JSON_SCHEMA_TEMPLATE = """{
  "title": {"value": "... or null", "status": "reported|not_reported|unclear", "evidence": [{"chunk_id": "...", "page": 1, "quote": "..."}]},
  "year": {"value": "YYYY or null", "status": "...", "evidence": [...]},
  "research_domain": {"value": "short phrase", "status": "...", "evidence": [...]},
  "study_type": {"value": "short phrase", "status": "...", "evidence": [...]},
  "dataset": {"value": "concise dataset summary", "status": "...", "evidence": [...]},
  "sample_size": {"value": "number + unit, e.g. 2,652 examinations", "status": "...", "evidence": [...]},
  "models": {"value": "models/comparators evaluated", "status": "...", "evidence": [...]},
  "evaluation_metrics": {"value": "comma-separated metrics", "status": "...", "evidence": [...]},
  "headline_results": [
    {
      "metric_name": "AUC",
      "role": "headline|comparator|subgroup|range|training|external_test|difference",
      "subject": "AI system / model / radiologists",
      "value": "0.840",
      "ci": "95% CI = 0.820 to 0.860 or null",
      "evidence": [{"chunk_id": "...", "page": 4, "quote": "..."}]
    }
  ],
  "key_finding": {"value": "1 concise sentence", "status": "...", "evidence": [...]},
  "limitations": {"value": "concise summary of stated limitations", "status": "...", "evidence": [...]}
}"""


def _make_paper_id(filename: str) -> str:
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug[:32] or "paper"


def profile_path_for(source_file: str, paper_id: str = None) -> Path:
    pid = paper_id or _make_paper_id(source_file)
    return PROFILES_DIR / f"{pid}.json"


def select_representative_chunks(
    paper_chunks,
    max_chunks: int = MAX_EXTRACTION_CHUNKS,
    max_chars: int = MAX_EXTRACTION_CHARS,
):
    """
    Pick high-signal chunks strictly from one paper covering abstract/title,
    dataset/sample size, methods/models, headline results, and limitations.
    """
    if not paper_chunks:
        return []

    def _page(c):
        p = c.get("metadata", {}).get("page", 999)
        return p if isinstance(p, int) else 999

    def _score_chunk(c):
        text = c.get("content", "")
        meta = c.get("metadata", {})
        low = text.lower()
        ev = classify_evidence_type(text, meta)
        s = 0.0
        if _page(c) == 1:
            s += 4.0
        if ev["has_headline_auc"]:
            s += 5.0
        if ev["has_ci_numeric"]:
            s += 3.0
        if ev["has_diff_value"]:
            s += 1.5
        if re.search(r"\blimitations?|weakness|drawback|future\s+work|further\s+investigation\b", low):
            s += 4.0
        if re.search(r"\bconclusions?\b", low):
            s += 2.5
        if re.search(r"\bsample|cohort|examinations?|exams?|patients?|cases?|datasets?\b", low):
            s += 1.5
        if re.search(r"\bmodels?|radiologists?|neural\s+network|cnn|d?ann|algorithm\b", low):
            s += 1.0
        if meta.get("content_type") == "table_row":
            s += 0.5
        return s

    selected = []
    selected_ids = set()
    total_chars = 0

    def _try_add(chunk):
        nonlocal total_chars
        cid = chunk["chunk_id"]
        if cid in selected_ids or len(selected) >= max_chunks:
            return False
        clen = len(chunk.get("content", "")) + 100
        if selected and total_chars + clen > max_chars:
            return False
        selected.append(chunk)
        selected_ids.add(cid)
        total_chars += clen
        return True

    # 1. Always grab early page 1 chunks (title, abstract, year, objective)
    p1 = [c for c in paper_chunks if _page(c) == 1]
    for c in p1[:4]:
        _try_add(c)

    # 2. Always grab up to 3 headline AUC/CI chunks (never miss overall results!)
    headline = [
        c for c in paper_chunks
        if classify_evidence_type(c.get("content", ""), c.get("metadata", {})).get("has_headline_auc")
    ]
    headline.sort(key=_score_chunk, reverse=True)
    for c in headline[:4]:
        _try_add(c)

    # 3. Always grab up to 2 limitations / conclusion chunks
    lim_chunks = [
        c for c in paper_chunks
        if re.search(r"\blimitations?|conclusions?|further\s+investigation|prospective\s+studies\b", c.get("content", ""), re.IGNORECASE)
    ]
    lim_chunks.sort(key=lambda c: (_page(c), -_score_chunk(c)), reverse=True)
    for c in lim_chunks[:3]:
        _try_add(c)

    # 4. Always grab up to 2 table rows if present (concise dataset/model stats)
    tables = [c for c in paper_chunks if c.get("metadata", {}).get("content_type") == "table_row"]
    for c in tables[:2]:
        _try_add(c)

    # 5. Fill remaining budget with highest-scoring chunks overall
    for c in sorted(paper_chunks, key=_score_chunk, reverse=True):
        if len(selected) >= max_chunks:
            break
        _try_add(c)

    # Sort by page for easier reading by the LLM
    selected.sort(key=lambda c: (_page(c), c.get("chunk_id", "")))
    return selected


def _strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    # Fallback: slice from first '{' to last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return text


def validate_profile_grounding(profile: PaperProfile, paper_chunks) -> PaperProfile:
    """
    Verify every cited chunk_id, page number, and metric value against the
    actual chunks of this paper. Flags anything unverified in review_flags.
    """
    chunk_map = {c["chunk_id"]: c for c in paper_chunks}
    flags = []

    def _validate_evidence_list(ev_list, field_label):
        valid = []
        for ev in ev_list:
            chunk = chunk_map.get(ev.chunk_id)
            if chunk is None:
                flags.append(f"{field_label}: unverified chunk_id '{ev.chunk_id}' removed")
                continue
            actual_page = chunk.get("metadata", {}).get("page")
            if isinstance(actual_page, int) and ev.page != actual_page:
                flags.append(
                    f"{field_label}: page corrected {ev.page}->{actual_page} for '{ev.chunk_id}'"
                )
                ev = EvidenceRef(chunk_id=ev.chunk_id, page=actual_page, quote=ev.quote)
            valid.append(ev)
        return valid

    # Validate core SourcedFields
    reported_count = 0
    missing = []
    for fname in CORE_PROFILE_FIELDS:
        field: SourcedField = getattr(profile, fname)
        if field.evidence:
            field.evidence = _validate_evidence_list(field.evidence, fname)
        if field.status == "reported" and field.value:
            reported_count += 1
            if not field.evidence:
                flags.append(f"{fname}: reported value has no verified evidence reference")
        else:
            missing.append(fname)

    # Validate typed HeadlineMetrics
    for idx, metric in enumerate(profile.headline_results):
        label = f"headline_results[{idx}]({metric.metric_name})"
        metric.evidence = _validate_evidence_list(metric.evidence, label)
        if not metric.evidence:
            flags.append(f"{label}: no verified evidence reference")
        else:
            # Verify at least one decimal/number from metric.value appears in cited chunk(s)
            nums = re.findall(r"\d+(?:\.\d+)?", metric.value.replace(",", ""))
            combined_text = " ".join(
                chunk_map[ev.chunk_id]["content"].replace(",", "")
                for ev in metric.evidence
                if ev.chunk_id in chunk_map
            )
            if nums and not any(n in combined_text for n in nums):
                flags.append(f"{label}: value '{metric.value}' not found literally in cited chunk(s)")

    profile.completeness_score = round(reported_count / len(CORE_PROFILE_FIELDS), 2)
    profile.missing_fields = missing
    profile.review_flags = flags
    return profile


def extract_paper_profile(
    source_file: str,
    paper_chunks,
    client=None,
    model_name: str = None,
    save: bool = True,
) -> PaperProfile:
    """Extract and validate a structured PaperProfile for one paper."""
    if not paper_chunks:
        raise ValueError(f"No chunks found for paper: {source_file}")

    paper_id = paper_chunks[0].get("metadata", {}).get("paper_id") or _make_paper_id(source_file)
    active_client = client or get_client()
    active_model = model_name or DEFAULT_GEMINI_MODEL

    selected = select_representative_chunks(paper_chunks)
    context_blocks = [
        f"[chunk_id={c['chunk_id']} | page={c.get('metadata', {}).get('page', 'N/A')} | "
        f"type={c.get('metadata', {}).get('content_type', 'text')}]\n{c['content'].strip()}"
        for c in selected
    ]
    prompt = (
        f"PAPER FILENAME: {source_file}\n\n"
        f"REQUIRED JSON SCHEMA:\n{JSON_SCHEMA_TEMPLATE}\n\n"
        f"PAPER CHUNKS:\n" + "\n\n".join(context_blocks) + "\n\nJSON:"
    )

    last_err = None
    data = None
    for attempt in range(2):
        response = active_client.interactions.create(
            model=active_model,
            system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
            input=prompt,
            generation_config={
                "max_output_tokens": 2600,
                "thinking_level": "low",
            },
            store=False,
            automatic_continuation=False,
            timeout=max(REQUEST_TIMEOUT, 45.0),
        )
        raw_json = _strip_json_fences(response.output_text)
        try:
            data = json.loads(raw_json)
            break
        except json.JSONDecodeError as exc:
            last_err = exc
    if data is None:
        raise ValueError(f"Gemini did not return valid JSON for {source_file}: {last_err}")

    # Parse safely into lean Pydantic schema
    kwargs = {
        "paper_id": paper_id,
        "source_file": source_file,
        "extraction_model": active_model,
        "extracted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for fname in CORE_PROFILE_FIELDS:
        raw_field = data.get(fname)
        if isinstance(raw_field, dict):
            kwargs[fname] = SourcedField.model_validate(raw_field)

    raw_metrics = data.get("headline_results") or []
    parsed_metrics = []
    for item in raw_metrics:
        if isinstance(item, dict):
            try:
                parsed_metrics.append(HeadlineMetric.model_validate(item))
            except Exception:
                continue
    kwargs["headline_results"] = parsed_metrics

    profile = PaperProfile(**kwargs)
    profile = validate_profile_grounding(profile, paper_chunks)

    if save:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = profile_path_for(source_file, paper_id)
        out_path.write_text(
            json.dumps(profile.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return profile


def load_all_profiles():
    """Load all cached PaperProfile objects from data/profiles/."""
    if not PROFILES_DIR.exists():
        return []
    profiles = []
    for path in sorted(PROFILES_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            profiles.append(PaperProfile.model_validate(data))
        except Exception:
            continue
    return profiles


def delete_profile(source_file: str):
    """Delete the saved profile JSON for a removed paper, if it exists."""
    if not PROFILES_DIR.exists():
        return
    for path in list(PROFILES_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("source_file") == source_file:
                path.unlink()
        except Exception:
            continue


def profiles_to_dataframe(profiles) -> pd.DataFrame:
    """Flatten PaperProfile list into a clean comparison DataFrame."""
    rows = []
    for p in profiles:
        headline_str = "; ".join(
            f"{m.metric_name} ({m.subject}): {m.value}"
            + (f" [{m.ci}]" if m.ci else "")
            for m in p.headline_results
            if m.role == "headline"
        )
        if not headline_str and p.headline_results:
            headline_str = "; ".join(
                f"{m.metric_name} [{m.role}]: {m.value}"
                for m in p.headline_results[:3]
            )
        pages = sorted({
            ev.page
            for fname in CORE_PROFILE_FIELDS
            for ev in getattr(p, fname).evidence
        } | {
            ev.page
            for m in p.headline_results
            for ev in m.evidence
        })

        rows.append({
            "Paper": p.source_file,
            "Year": p.year.value or "—",
            "Domain": p.research_domain.value or "—",
            "Study Type": p.study_type.value or "—",
            "Dataset": p.dataset.value or "—",
            "Sample Size": p.sample_size.value or "—",
            "Models": p.models.value or "—",
            "Metrics": p.evaluation_metrics.value or "—",
            "Headline Results": headline_str or "—",
            "Limitations": p.limitations.value or "—",
            "Completeness": f"{int(p.completeness_score * 100)}%",
            "Pages Cited": ", ".join(str(pg) for pg in pages) if pages else "—",
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Extract structured profiles for indexed papers.")
    parser.add_argument("--force", action="store_true", help="Re-extract even if cached profile exists.")
    parser.add_argument("--model", default=None, help="Override Gemini model name.")
    args = parser.parse_args()

    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Index metadata not found: {METADATA_PATH}")

    chunks = json.loads(METADATA_PATH.read_text(encoding="utf-8")).get("chunks", [])
    by_paper = {}
    for ch in chunks:
        src = ch.get("metadata", {}).get("source_file", "Unknown")
        by_paper.setdefault(src, []).append(ch)

    existing = {p.source_file for p in load_all_profiles()}
    client = get_client()

    for source_file in sorted(by_paper):
        if source_file in existing and not args.force:
            print(f"[SKIP] Cached profile exists: {source_file}")
            continue
        print(f"Extracting profile for: {source_file} ...", flush=True)
        profile = extract_paper_profile(
            source_file, by_paper[source_file], client=client, model_name=args.model
        )
        print(
            f"  -> Saved! completeness={int(profile.completeness_score * 100)}% | "
            f"metrics={len(profile.headline_results)} | flags={len(profile.review_flags)}"
        )
        if profile.review_flags:
            for fl in profile.review_flags:
                print(f"     [FLAG] {fl}")


if __name__ == "__main__":
    main()
