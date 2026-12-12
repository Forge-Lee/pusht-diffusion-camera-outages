#!/usr/bin/env python3
"""Evaluate an existing policy with clean RGB or one fixed camera outage."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def make_fixed_mask(mode, horizon, warmup, missing, burst_length, seed):
    mask = [False] * horizon
    if mode == "clean":
        return mask
    if mode != "burst" or missing != burst_length:
        raise ValueError("The fixed protocol uses one contiguous burst.")
    if not 1 <= warmup < horizon or warmup + missing > horizon:
        raise ValueError("The outage must fit after at least one fresh frame.")
    mask[warmup:warmup + missing] = [True] * missing
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--condition", required=True, choices=["clean", "fixed"])
    parser.add_argument("--outage-start", type=int, default=16)
    parser.add_argument("--outage-length", type=int, default=60)
    parser.add_argument("--policy-seed-base", type=int, default=20000)
    parser.add_argument("--loss-seed-base", type=int, default=60000)
    parser.add_argument("--save-video", action="store_true")
    args, forwarded = parser.parse_known_args()
    reserved = {"--entry", "--loss-mode", "--missing-frames", "--burst-length",
                "--warmup-steps", "--rng-mode"}
    if any(item.split("=", 1)[0] in reserved for item in forwarded):
        parser.error("Use --condition, --outage-start and --outage-length.")
    if args.outage_start < 1 or args.outage_length < 1:
        parser.error("Outage start and length must be positive.")

    support = Path(__file__).resolve().parent / "support"
    sys.path.insert(0, str(Path.cwd()))
    sys.path.insert(0, str(support))
    import eval_frame_loss
    import run_deterministic
    import lerobot.scripts.eval as native_eval

    output_arg = eval_frame_loss.cli_value(forwarded, "--output_dir")
    if output_arg is None:
        parser.error("Pass --output_dir with a new output directory.")
    output = Path(output_arg)
    if output.exists() and any(output.iterdir()):
        parser.error(f"Choose a new empty output directory: {output}")

    forwarded_custom = [
        "--entry=frame-loss",
        "--loss-mode=" + ("clean" if args.condition == "clean" else "burst"),
        f"--warmup-steps={args.outage_start}",
        f"--missing-frames={args.outage_length}",
        f"--burst-length={args.outage_length}",
        "--rng-mode=paired",
        f"--policy-seed-base={args.policy_seed_base}",
        f"--loss-seed-base={args.loss_seed_base}",
    ]
    previous_mask = eval_frame_loss.make_mask
    previous_eval_policy = native_eval.eval_policy
    previous_argv = sys.argv[:]
    eval_frame_loss.make_mask = make_fixed_mask

    def eval_policy_with_video_choice(*call_args, **call_kwargs):
        call_kwargs["max_episodes_rendered"] = 1 if args.save_video else 0
        return previous_eval_policy(*call_args, **call_kwargs)

    native_eval.eval_policy = eval_policy_with_video_choice
    sys.argv = [sys.argv[0], *forwarded_custom, *forwarded]
    try:
        run_deterministic.main()
    finally:
        eval_frame_loss.make_mask = previous_mask
        native_eval.eval_policy = previous_eval_policy
        sys.argv = previous_argv

    metadata = {
        "protocol": "single_fixed_outage_v1",
        "condition": args.condition,
        "outage_start_zero_based": args.outage_start,
        "outage_length": args.outage_length,
        "first_recovered_step": args.outage_start + args.outage_length,
        "policy_seed_base": args.policy_seed_base,
        "loss_seed_base": args.loss_seed_base,
        "mask_placement": "fixed; the loss RNG seed does not change onset",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "arguments": forwarded,
        "video_recorded": args.save_video,
    }
    (output / "fixed_outage_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
