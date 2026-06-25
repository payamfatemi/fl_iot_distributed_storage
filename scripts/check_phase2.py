from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Smoke check Phase 2 using synthetic Phase 1 data.")
    parser.add_argument("--config", default="configs/article_config.yaml")
    args = parser.parse_args()

    commands = [
        [sys.executable, "scripts/check_phase1.py", "--config", args.config],
        [sys.executable, "scripts/build_network_state.py", "--dataset", "ton_iot", "--config", args.config, "--node-count", "20", "--storage-capacity", "100", "--data-generation-rate", "1.0", "--max-items", "30"],
        [sys.executable, "scripts/build_network_state.py", "--dataset", "iot23", "--config", args.config, "--node-count", "20", "--storage-capacity", "100", "--data-generation-rate", "1.0", "--max-items", "30"],
    ]
    for cmd in commands:
        subprocess.run(cmd, cwd=ROOT, check=True)
    print("Phase 2 check passed.")


if __name__ == "__main__":
    main()
