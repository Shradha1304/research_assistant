"""
Validator for candidate Research Gap findings.

Enforces strict epistemic guardrails:
  1. Verifies affected papers exist in the analyzed corpus.
  2. Downgrades any `observed_gap` without supporting evidence references
     (unless it directly tracks internal QA `evidence_quality` flags).
  3. Checks every `research_hypothesis` links back to >=1 motivating gap ID.
  4. Flags overclaiming phrasing that presents small-sample observations as
     settled facts about the entire wider literature.
"""

import re
from typing import List

from gap_schema import GapFinding
from paper_schema import PaperProfile

OVERCLAIM_PATTERNS = re.compile(
    r"\b(?:no\s+study\s+has\s+ever|unexplored\s+field|completely\s+unknown\s+in\s+the\s+literature|"
    r"never\s+been\s+studied|proven\s+gap\s+in\s+the\s+literature)\b",
    re.IGNORECASE,
)


def validate_gaps(
    findings: List[GapFinding],
    profiles: List[PaperProfile],
) -> List[GapFinding]:
    """Validate and calibrate epistemic levels/statuses of candidate gap findings."""
    valid_papers = {p.source_file for p in profiles}
    all_ids = {f.gap_id for f in findings}
    validated: List[GapFinding] = []

    for f in findings:
        notes = list(f.validation_notes)

        # 1. Verify referenced papers exist
        unknown_papers = [pf for pf in f.affected_papers if pf not in valid_papers]
        if unknown_papers:
            notes.append(f"Removed unknown paper reference(s): {unknown_papers}")
            f.affected_papers = [pf for pf in f.affected_papers if pf in valid_papers]

        # 2. Check for overclaiming language
        if OVERCLAIM_PATTERNS.search(f.description) or (
            f.suggested_direction and OVERCLAIM_PATTERNS.search(f.suggested_direction)
        ):
            notes.append("Overclaiming literature wording detected — downgraded to needs_review.")
            f.validation_status = "needs_review"
            f.confidence = "low"
            if f.level == "observed_gap":
                f.level = "potential_gap"
            f.validation_notes = notes
            validated.append(f)
            continue

        # 3. Validate by epistemic level
        if f.level == "research_hypothesis":
            valid_links = [gid for gid in f.supporting_gap_ids if gid in all_ids]
            f.supporting_gap_ids = valid_links
            if valid_links:
                f.validation_status = "weakly_supported"
                notes.append(
                    f"Hypothesis grounded in {len(valid_links)} corpus observation(s); "
                    "requires broader literature review."
                )
            else:
                f.validation_status = "needs_review"
                notes.append("Hypothesis lacks linked motivating observations.")
            f.confidence = "low"

        elif f.level == "observed_gap":
            if f.category == "evidence_quality":
                f.validation_status = "supported"
                notes.append("Grounded in deterministic automated QA review flags.")
            elif f.evidence:
                f.validation_status = "supported"
                notes.append(
                    f"Supported by {len(f.evidence)} cited profile evidence reference(s) "
                    f"within the {len(profiles)}-paper analyzed sample."
                )
            else:
                f.level = "potential_gap"
                f.validation_status = "weakly_supported"
                f.confidence = "low"
                notes.append(
                    "Downgraded from observed_gap to potential_gap (no direct evidence refs)."
                )

        else:  # potential_gap
            f.validation_status = "weakly_supported" if f.evidence else "needs_review"
            notes.append(
                "Treated as a sample-level pattern worth investigating — not a confirmed literature gap."
            )

        # 4. Small-corpus humility cap: with <= 3 papers, never mark non-QA gaps 'high' confidence
        if len(profiles) <= 3 and f.category != "evidence_quality" and f.confidence == "high":
            f.confidence = "medium"
            notes.append("Confidence capped at 'medium' due to small corpus size (<= 3 papers).")

        f.validation_notes = notes
        validated.append(f)

    return validated
