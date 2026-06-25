from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke check Phase 1 without requiring real TON_IoT or IoT-23 files.")
    parser.add_argument("--config", default="configs/article_config.yaml")
    args = parser.parse_args()

    root = Path.cwd()
    commands = [
        [sys.executable, "scripts/prepare_data.py", "--dataset", "ton_iot", "--config", args.config, "--node-count", "20", "--max-samples", "600", "--max-items", "30", "--synthetic-smoke"],
        [sys.executable, "scripts/prepare_data.py", "--dataset", "iot23", "--config", args.config, "--node-count", "20", "--max-samples", "600", "--max-items", "30", "--synthetic-smoke"],
    ]
    for cmd in commands:
        subprocess.run(cmd, cwd=root, check=True)
    print("Phase 1 check passed.")


if __name__ == "__main__":
    main()
