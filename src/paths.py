from __future__ import annotations

from pathlib import Path

KOD_ROOT = Path(__file__).resolve().parents[1]
DOCS_ROOT = KOD_ROOT.parent
DATA_RAW = KOD_ROOT / "data" / "raw"
DATA_FIXTURE = KOD_ROOT / "data" / "fixture"
DATA_PROCESSED = KOD_ROOT / "data" / "processed"
REPORTS = KOD_ROOT / "reports"
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"
SEKILLER = DOCS_ROOT / "sekiller"
CONFIGS = KOD_ROOT / "configs"


def ensure_dirs() -> None:
    for p in (DATA_RAW, DATA_FIXTURE, DATA_PROCESSED, TABLES, FIGURES, SEKILLER):
        p.mkdir(parents=True, exist_ok=True)
