"""
PDF extraction text normalization utilities.

Repairs common PDF artifacts (ligatures, font-encoded math symbols, wrapped
hyphenation, curly punctuation) and adds canonical scientific abbreviations
while preserving numerical expressions intact.
"""

import re
import unicodedata

# Common PDF ligatures
LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}

# Known font-encoding symbol substitutions observed in scientific PDFs
SYMBOL_MAP = {
    "\u00bc": " = ",   # '¼' emitted in place of '=' by some journal fonts
    "\u00fe": "+",     # 'þ' emitted in place of '+' in signed deltas (e.g. þ0.038)
    "\u2013": "-",     # en-dash
    "\u2014": "-",     # em-dash
    "\u2018": "'",     # left single quote
    "\u2019": "'",     # right single quote
    "\u201c": '"',     # left double quote
    "\u201d": '"',     # right double quote
    "\u2212": "-",     # Unicode minus sign
    "\u00a0": " ",     # non-breaking space
    "\u00b6": " ",     # stray pilcrow line-break artifact
}

# Terminology normalisation patterns: append canonical abbreviation when absent
TERM_EXPANSIONS = [
    (
        re.compile(
            r"\b(area under the (?:ROC|receiver operating characteristic) curve)\b(?!\s*\(AUC\))",
            re.IGNORECASE,
        ),
        r"\1 (AUC)",
    ),
]


def normalize_pdf_text(text: str) -> str:
    """Repair common PDF extraction artifacts and normalize whitespace."""
    if not text:
        return ""

    text = text.replace("\x00", "")

    # 1. Replace ligatures explicitly before general cleanup
    for src, dst in LIGATURE_MAP.items():
        if src in text:
            text = text.replace(src, dst)

    # 2. Repair known garbled math and punctuation symbols
    for src, dst in SYMBOL_MAP.items():
        if src in text:
            text = text.replace(src, dst)

    # 3. Repair mid-word PDF line-wrap hyphenation (e.g., "radiolog- ists" -> "radiologists")
    # Preserve real hyphenated compounds starting with uppercase (e.g., "BI-RADS", "U-statistics").
    text = re.sub(r"\b([a-z]{3,})-\s+([a-z]{2,})\b", r"\1\2", text)

    # 4. Normalize terminology (append canonical abbreviation where missing)
    for pattern, replacement in TERM_EXPANSIONS:
        text = pattern.sub(replacement, text)

    # 5. Clean spacing around repaired '=' while keeping numbers intact
    text = re.sub(r"\s*=\s*", " = ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Clean space before closing punctuation/brackets
    text = re.sub(r"\s+([,.;:)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)

    return text.strip()


def has_numeric_evidence(text: str) -> bool:
    """
    Return True if `text` contains quantitative numerical results
    (decimals, percentages, ranges, or counts), not just year citations.
    """
    if not text:
        return False

    # Decimals (e.g., 0.840, 0.82), percentages (e.g., 95%, 73.7%),
    # or explicit metric comparisons/ranges (e.g., "0.820 to 0.860", "= 0.026").
    if re.search(r"\b\d+\.\d+\b", text):
        return True
    if re.search(r"\b\d+(?:\.\d+)?%", text):
        return True
    if re.search(r"\b\d+\s*(?:to|-)\s*\d+\b", text):
        return True
    # Significant standalone counts (exclude 4-digit years like 2019)
    for match in re.finditer(r"\b(\d{2,})\b", text):
        num = int(match.group(1))
        if not (1900 <= num <= 2099):
            return True
    return False
