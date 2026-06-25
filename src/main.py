from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.logger import setup_logger
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 bootstrap for FL-IoT distributed storage simulation.")
    parser.add_argument("--config", default="configs/article_config.yaml", help="Path to YAML configuration file.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=Path.cwd())

    seed = int(config["project"].get("random_seed", 42))
    set_seed(seed)

    logger = setup_logger(
        name="phase0",
        log_file=config["logging"].get("log_file", "outputs/logs/fl_iot_storage.log"),
        level=config["logging"].get("level", "INFO"),
    )
    logger.info("Phase 0 configuration validated.")

    save_json(
        {
            "phase": 0,
            "status": "passed",
            "project": config["project"]["name"],
            "seed": seed,
            "datasets": config["article_fixed_settings"]["datasets"],
        },
        "outputs/results/json/phase0_check.json",
    )
    print("Phase 0 check passed.")


if __name__ == "__main__":
    main()
