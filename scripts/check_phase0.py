from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.logger import setup_logger
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Phase 0 configuration and directories.")
    parser.add_argument("--config", default="configs/article_config.yaml")
    args = parser.parse_args()

    config = load_yaml(args.config)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)

    seed = int(config["project"].get("random_seed", 42))
    set_seed(seed)

    logger = setup_logger(
        name="phase0_check",
        log_file=ROOT / config["logging"].get("log_file", "outputs/logs/fl_iot_storage.log"),
        level=config["logging"].get("level", "INFO"),
    )
    logger.info("Phase 0 check passed.")

    save_json(
        {
            "phase": 0,
            "status": "passed",
            "config": str(Path(args.config)),
            "seed": seed,
            "article_fixed_settings_detected": True,
            "assumed_reproducibility_settings_detected": True,
        },
        ROOT / "outputs/results/json/phase0_check.json",
    )
    print("Phase 0 check passed.")


if __name__ == "__main__":
    main()
