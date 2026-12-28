"""
Persistent paper registry ensuring stable aliases ('Paper 1', 'Paper 2', ...)
that never shift when new papers are added to the corpus.
"""

import json
import re
from pathlib import Path
from typing import Dict, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = PROJECT_ROOT / "data" / "paper_registry.json"


def _make_paper_id(filename: str) -> str:
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug[:32] or "paper"


def load_registry() -> Dict[str, dict]:
    if not REGISTRY_PATH.exists():
        return {}
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_registry(registry: Dict[str, dict]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def ensure_registered(source_files: Iterable[str]) -> Dict[str, dict]:
    """Ensure every filename has a persistent, non-shifting 'Paper N' alias."""
    registry = load_registry()
    used_numbers = {
        int(entry["number"])
        for entry in registry.values()
        if isinstance(entry.get("number"), int)
    }
    next_num = max(used_numbers, default=0) + 1
    changed = False

    for source_file in sorted(set(source_files)):
        if source_file not in registry:
            registry[source_file] = {
                "number": next_num,
                "alias": f"Paper {next_num}",
                "paper_id": _make_paper_id(source_file),
            }
            next_num += 1
            changed = True

    if changed:
        save_registry(registry)
    return registry


def get_aliases_for_files(source_files: Iterable[str]) -> Dict[str, str]:
    """Return {source_file: 'Paper N'} using persistent registry numbers."""
    files = list(source_files)
    registry = ensure_registered(files)
    return {
        sf: registry[sf]["alias"]
        for sf in sorted(set(files), key=lambda f: registry[f]["number"])
    }


def resolve_alias_to_file(paper_number: int, available_files: Iterable[str]):
    """Resolve 'Paper N' to its matching source_file if currently indexed."""
    available = set(available_files)
    registry = ensure_registered(available)
    for sf, entry in registry.items():
        if entry.get("number") == paper_number and sf in available:
            return sf
    return None
