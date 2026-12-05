#!/usr/bin/env python3
"""Proje1a tek komut: veri → pencereler → görüntüler → eğitim → tablolar/şekiller.

Örnekler:
  python run_pipeline.py --source fixture
  python run_pipeline.py --source cicids2017
  python run_pipeline.py --source fixture --config configs/smoke.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import main  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Proje1a RGB/GAF/RP + CNN + füzyon boru hattı")
    p.add_argument(
        "--source",
        choices=("auto", "fixture", "cicids2017"),
        default="auto",
        help="auto: data/raw CSV varsa CICIDS2017, yoksa sentetik fixture",
    )
    p.add_argument("--config", type=Path, default=None, help="YAML yapılandırma (varsayılan configs/default.yaml)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(source=args.source, config_path=args.config)
