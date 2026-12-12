"""Recreate the seed-3001 control checkpoints in an installed legacy LeRobot environment."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=["A", "B"])
    p.add_argument("--base-checkpoint", required=True, type=Path)
    p.add_argument("--dataset-home", required=True, type=Path,
                   help="Parent of lerobot/pusht/meta/info.json")
    p.add_argument("--runs", required=True, type=Path)
    a = p.parse_args()
    home, base = a.dataset_home.resolve(), a.base_checkpoint.resolve()
    for f in (home/"lerobot/pusht/meta/info.json", base/"model.safetensors", base/"config.json"):
        if not f.is_file():
            p.error(f"Missing input: {f}")
    tag = {"A": "midterm_A_clean_1k", "B": "midterm_B_burst10_1k"}[a.arm]
    out = a.runs.resolve()/tag
    if out.exists():
        p.error(f"Output exists: {out}. Use a fresh --runs directory.")
    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(LEROBOT_HOME=str(home), HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.scripts import train as upstream

    # The historical parser inspects sys.argv for model overrides. Only our
    # wrapper consumes the CLI; pass the materialized config to the trainer.
    sys.argv = sys.argv[:1]
    cfg = TrainPipelineConfig.from_pretrained(ROOT/"configs/seed3001.json")
    cfg.policy.pretrained_path = base
    cfg.output_dir, cfg.job_name = out, tag
    if a.arm == "A":
        upstream.init_logging()
        upstream.train(cfg)
    else:
        sys.path.insert(0, str(ROOT/"helpers/support"))
        import train_pusht_burst
        with patch.object(upstream, "train", partial(upstream.train, cfg)):
            train_pusht_burst.main()


if __name__ == "__main__":
    main()
