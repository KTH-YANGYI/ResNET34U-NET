#!/usr/bin/env python3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase2_extra_combo_models import register_extra_combo_models


register_extra_combo_models()

from scripts.infer_holdout import main  # noqa: E402


if __name__ == "__main__":
    main()
