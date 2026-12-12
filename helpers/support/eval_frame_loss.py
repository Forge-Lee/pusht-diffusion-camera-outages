#!/usr/bin/env python3
"""Camera-freeze evaluation for LeRobot 3c0a209, visual Diffusion Policy, batch=1.

Custom flags use hyphens; all remaining flags are forwarded to LeRobot's eval CLI.
Only RGB inputs are replaced. This script does not train or change model weights.
"""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random
import sys


def make_mask(mode, horizon, warmup, missing, burst_length, seed):
    """Exact planned budget; burst blocks have at least one fresh step between them."""
    if horizon < 1 or not 1 <= warmup <= horizon:
        raise ValueError("Require horizon >= 1 and 1 <= warmup <= horizon.")
    if not 0 <= missing <= horizon - warmup:
        raise ValueError("Missing-frame budget exceeds steps available after warmup.")
    mask = [False] * horizon
    if mode == "clean" or missing == 0:
        return mask
    rng = random.Random(seed)  # independent of Python/NumPy/Torch global RNGs
    if mode == "random":
        for step in rng.sample(range(warmup, horizon), missing):
            mask[step] = True
    elif mode == "burst":
        if burst_length < 1 or missing % burst_length:
            raise ValueError("For burst mode, missing must be divisible by burst length.")
        blocks = missing // burst_length
        # Uniform weak composition of surplus fresh steps into blocks+1 gaps.
        surplus = horizon - warmup - missing - (blocks - 1)
        if surplus < 0:
            raise ValueError("Insufficient fresh steps to separate the requested bursts.")
        bars = sorted(rng.sample(range(surplus + blocks), blocks))
        boundaries = [-1] + bars + [surplus + blocks]
        gaps = [b - a - 1 for a, b in zip(boundaries, boundaries[1:])]
        cursor = warmup + gaps[0]
        for block in range(blocks):
            mask[cursor:cursor + burst_length] = [True] * burst_length
            cursor += burst_length
            if block + 1 < blocks:
                cursor += 1 + gaps[block + 1]
    else:
        raise ValueError(f"Unknown loss mode: {mode}")
    assert sum(mask) == missing
    return mask


def apply_frame(image, last_valid, dropped):
    """Clone fresh images to keep the stored valid frame independent of input storage."""
    if dropped:
        if last_valid is None:
            raise RuntimeError("Cannot drop an image before the first valid image.")
        return last_valid, last_valid
    return image, image.clone()


def cli_value(args, flag):
    for index, value in enumerate(args):
        if value.startswith(flag + "="):
            return value.split("=", 1)[1]
        if value == flag and index + 1 < len(args):
            return args[index + 1]
    return None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--loss-mode", choices=["clean", "random", "burst"], default="clean")
    parser.add_argument("--missing-frames", type=int, default=60)
    parser.add_argument("--burst-length", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--loss-seed-base", type=int, default=30000)
    parser.add_argument("--policy-seed-base", type=int, default=20000)
    parser.add_argument("--rng-mode", choices=["paired", "legacy"], default="paired",
                        help="paired reseeds policy sampling per episode; legacy preserves original RNG flow")
    parser.add_argument("--image-key", default="observation.image")
    options, forwarded = parser.parse_known_args()
    output = cli_value(forwarded, "--output_dir")
    if output is None:
        parser.error("Pass an explicit --output_dir=... (a new directory).")
    if cli_value(forwarded, "--eval.batch_size") != "1":
        parser.error("This pilot requires explicit --eval.batch_size=1.")
    if cli_value(forwarded, "--seed") is None:
        parser.error("Pass an explicit integer --seed=... for environment initializations.")
    if options.loss_seed_base < 0 or options.policy_seed_base < 0:
        parser.error("Seed bases must be non-negative.")
    return options, forwarded, Path(output)


def main():
    options, forwarded, output = parse_args()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a new output directory; {output} already contains files.")
    # Import only after argument parsing, so --help works without the GPU environment.
    import numpy as np
    import torch
    import lerobot.scripts.eval as original

    if original.rollout.__module__ != "lerobot.scripts.eval":
        raise RuntimeError("Unexpected rollout implementation; check the LeRobot version.")
    original_rollout = original.rollout
    summaries = []

    def rollout_with_frame_loss(env, policy, seeds=None, return_observations=False,
                               render_callback=None):
        if env.num_envs != 1 or seeds is None or len(seeds) != 1:
            raise ValueError("Requires one environment and one explicit seed per rollout.")
        if return_observations:
            raise ValueError("Observation export is disabled: original export would contain fresh RGB.")
        env_seed = int(seeds[0])
        horizon = int(env.call("_max_episode_steps")[0])
        loss_seed = options.loss_seed_base + env_seed
        policy_seed = (options.policy_seed_base + env_seed) % (2**32)
        mask = make_mask(options.loss_mode, horizon, options.warmup_steps,
                         options.missing_frames, options.burst_length, loss_seed)
        n_obs = int(policy.config.n_obs_steps)
        image_features = set(policy.config.image_features)
        if image_features != {options.image_key}:
            raise ValueError(f"Requires exactly one RGB input {options.image_key!r}; got {image_features}")
        output.mkdir(parents=True, exist_ok=True)
        trace_dir = output / "frame_loss"
        trace_dir.mkdir(exist_ok=True)
        prefix = trace_dir / f"episode_{len(summaries):03d}_seed_{env_seed}"
        prefix.with_suffix(".plan.json").write_text(json.dumps({
            "env_seed": env_seed, "loss_seed": loss_seed,
            "policy_seed": policy_seed if options.rng_mode == "paired" else None,
            "rng_mode": options.rng_mode, "horizon": horizon,
            "planned_missing_frames": sum(mask), "mask": mask,
        }, indent=2))
        if options.rng_mode == "paired":
            # Reset independently for each episode so earlier termination cannot change
            # the random actions sampled in later paired episodes.
            random.seed(policy_seed)
            np.random.seed(policy_seed)
            torch.manual_seed(policy_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(policy_seed)
        original_select = policy.select_action
        had_instance_method = "select_action" in policy.__dict__
        previous_instance_method = policy.__dict__.get("select_action")
        last_valid = None
        acquisition_step = None
        age_history = deque(maxlen=n_obs)
        rows = []

        def select_with_frame_loss(batch):
            nonlocal last_valid, acquisition_step
            step = len(rows)
            if step >= horizon:
                raise RuntimeError("Rollout exceeded the precomputed mask horizon.")
            image = batch[options.image_key]
            if image.ndim != 4 or image.shape[0] != 1:
                raise ValueError(f"Expected RGB tensor (1,C,H,W); got {tuple(image.shape)}")
            dropped = mask[step]
            delivered, last_valid = apply_frame(image, last_valid, dropped)
            if not dropped:
                acquisition_step = step
            # Acquisition time, not queue insertion time, determines image age.
            if not age_history:
                age_history.extend([acquisition_step] * n_obs)
            else:
                age_history.append(acquisition_step)
            queues = getattr(policy, "_queues", {})
            if "action" not in queues:
                raise RuntimeError("Policy action queue changed; replan detection needs updating.")
            replanning = len(queues["action"]) == 0
            # Shallow copy leaves current proprioception untouched.
            delivered_batch = dict(batch)
            delivered_batch[options.image_key] = delivered
            action = original_select(delivered_batch)
            rows.append({
                "step": step, "dropped": dropped,
                "image_acquisition_step": acquisition_step,
                "image_age": step - acquisition_step,
                "history_image_ages": [step - t for t in age_history],
                "replanning": replanning,
            })
            return action

        policy.select_action = select_with_frame_loss
        try:
            result = original_rollout(env, policy, seeds=seeds,
                                      return_observations=False, render_callback=render_callback)
        finally:
            if had_instance_method:
                policy.select_action = previous_instance_method
            else:
                delattr(policy, "select_action")
        rewards = result["reward"][0].cpu().tolist()
        actions = result["action"][0].cpu().tolist()
        if len(rows) != len(rewards):
            raise RuntimeError("Trace length does not match rollout length.")
        for row, reward, action in zip(rows, rewards, actions):
            row.update(reward=reward, action=action)
        prefix.with_suffix(".trace.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
        actual_missing = sum(row["dropped"] for row in rows)
        replan_ages = [row["image_age"] for row in rows if row["replanning"]]
        summary = {
            "env_seed": env_seed, "policy_seed": policy_seed if options.rng_mode == "paired" else None,
            "loss_seed": loss_seed, "planned_missing_frames": sum(mask),
            "steps": len(rows), "actual_missing_frames": actual_missing,
            "actual_missing_fraction": actual_missing / len(rows),
            "max_image_age": max(row["image_age"] for row in rows),
            "mean_latest_image_age_at_replanning": sum(replan_ages) / len(replan_ages),
            "success": bool(result["success"][0].any().item()),
            "max_normalized_reward": max(rewards),
            "trace": str(prefix.with_suffix(".trace.jsonl")),
        }
        summaries.append(summary)
        (output / "frame_loss_summary.json").write_text(json.dumps({
            "options": vars(options), "per_episode": summaries,
        }, indent=2))
        return result

    original.rollout = rollout_with_frame_loss
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    (output / "frame_loss_config.json").write_text(json.dumps({
        "options": vars(options), "lerobot_arguments": forwarded,
        "script_sha256": script_hash,
        "note": "Matching planned budgets applies to the full horizon; early termination changes actual exposure.",
    }, indent=2))
    sys.argv = [sys.argv[0]] + forwarded
    original.init_logging()
    try:
        original.eval()
    finally:
        original.rollout = original_rollout


if __name__ == "__main__":
    main()
