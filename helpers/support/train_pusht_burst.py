#!/usr/bin/env python3
"""Train LeRobot 3c0a209 Diffusion Policy with held RGB on Push-T v2.0.

Run from the LeRobot checkout. Pass the same train.py arguments used for the
clean control, except for a new output_dir. The original trainer is unchanged.
"""

import json
import logging
import math
import random
from pathlib import Path


IMAGE = "observation.image"
BURST_LENGTH = 10
WARMUP = 16
DROP_FRACTION = 0.20
MASK_SEED_BASE = 91000


def burst_starts(length, episode):
    """Plan separated, complete bursts using a private RNG for each demo."""
    desired = math.floor(length * DROP_FRACTION / BURST_LENGTH + 0.5)
    capacity = max(0, (length - WARMUP + 1) // (BURST_LENGTH + 1))
    count = min(desired, capacity)
    if not count:
        return []
    # Expanding the gaps between the sampled positions leaves a fresh frame
    # between consecutive bursts, so start - 1 is always a valid RGB source.
    compressed = range(WARMUP, length - count * BURST_LENGTH + 1)
    positions = sorted(random.Random(MASK_SEED_BASE + episode).sample(compressed, count))
    return [start + i * BURST_LENGTH for i, start in enumerate(positions)]


def make_schedule(spans, total_frames):
    sources = list(range(total_frames))
    plan = []
    cursor = 0
    for episode, (lo, hi) in enumerate(spans):
        if lo != cursor or not lo < hi <= total_frames:
            raise RuntimeError(f"Unexpected dataset indices for episode {episode}: {lo}:{hi}")
        starts = burst_starts(hi - lo, episode)
        for start in starts:
            sources[lo + start : lo + start + BURST_LENGTH] = [lo + start - 1] * BURST_LENGTH
        plan.append({"episode": episode, "length": hi - lo, "burst_starts": starts})
        cursor = hi
    if cursor != total_frames:
        raise RuntimeError("The episode indices do not cover the training dataset.")
    return sources, plan


def held_queries(query_indices, sources):
    if query_indices is None or IMAGE not in query_indices or len(query_indices[IMAGE]) != 2:
        raise RuntimeError("Expected two Push-T RGB indices for each training sample.")
    original = query_indices[IMAGE]
    held = [sources[i] for i in original]
    n_held = sum(a != b for a, b in zip(original, held))
    if not n_held:
        return query_indices, 0
    # The original index dictionary has already been used for state/action
    # and padding. Remap just the RGB key in the copy sent to the video reader.
    return {**query_indices, IMAGE: held}, n_held


def check_other_fields(clean, held, torch):
    if clean.keys() != held.keys():
        raise RuntimeError("RGB augmentation changed the training sample's keys.")
    for key, value in clean.items():
        if key == IMAGE:
            continue
        equal = torch.equal(value, held[key]) if isinstance(value, torch.Tensor) else value == held[key]
        if not equal:
            raise RuntimeError(f"RGB augmentation changed {key!r}.")


def audit_and_attach(dataset, spans, sources, plan, counts):
    """Exercise one moving burst and its recovery through actual video decoding."""
    import numpy as np
    import torch

    get_timestamps = dataset._get_query_timestamps

    def timestamps_with_hold(current_ts, query_indices=None):
        indices, n_held = held_queries(query_indices, sources)
        timestamps = get_timestamps(current_ts, indices)
        counts["windows"] += 1
        counts["rgb_slots"] += len(indices[IMAGE])
        counts["held_rgb_slots"] += n_held
        return timestamps

    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            for entry, (lo, hi) in zip(plan, spans):
                for start in entry["burst_starts"]:
                    first = lo + start
                    recovery = first + BURST_LENGTH
                    if recovery >= hi:
                        continue
                    last_rgb = dataset[first - 1][IMAGE][-1]
                    clean_inside = dataset[recovery - 1]
                    if torch.equal(last_rgb, clean_inside[IMAGE][-1]):
                        continue
                    clean_recovery = dataset[recovery]
                    dataset._get_query_timestamps = timestamps_with_hold
                    try:
                        inside, after = dataset[recovery - 1], dataset[recovery]
                        if not torch.equal(inside[IMAGE], last_rgb.expand_as(inside[IMAGE])):
                            raise RuntimeError("The RGB history did not hold the last valid frame.")
                        if not torch.equal(after[IMAGE][0], last_rgb):
                            raise RuntimeError("Recovery history should still include the held frame.")
                        if not torch.equal(after[IMAGE][-1], clean_recovery[IMAGE][-1]):
                            raise RuntimeError("The latest RGB did not recover at the end of the burst.")
                        check_other_fields(clean_inside, inside, torch)
                        check_other_fields(clean_recovery, after, torch)
                    except Exception:
                        dataset._get_query_timestamps = get_timestamps
                        raise
                    for key in counts:
                        counts[key] = 0
                    return {"episode": entry["episode"], "first_missing": start, "first_fresh": start + BURST_LENGTH}
            raise RuntimeError("Could not find a moving training burst with a recovery frame to verify.")
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    from safetensors import safe_open

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.scripts import train as upstream

    upstream.init_logging()
    native_make_dataset = upstream.make_dataset
    run = {}
    counts = {"windows": 0, "rgb_slots": 0, "held_rgb_slots": 0}

    def make_augmented_dataset(cfg):
        if cfg.num_workers != 0:
            raise ValueError("Use --num_workers=0 (same as the clean control).")
        if cfg.resume or cfg.online.steps or not cfg.save_checkpoint or cfg.offline.steps < 1:
            raise ValueError("Use a new offline fine-tuning run with checkpoint saving enabled.")
        if cfg.policy.type != "diffusion" or not cfg.policy.pretrained_path:
            raise ValueError("Use the original pretrained Diffusion Policy via --policy.path.")

        dataset = native_make_dataset(cfg)
        if dataset.repo_id != "lerobot/pusht" or dataset.episodes is not None:
            raise ValueError("Use the full lerobot/pusht dataset, matching the clean control.")
        if dataset.image_transforms is not None or list(dataset.meta.video_keys) != [IMAGE]:
            raise ValueError("Expected one Push-T RGB video stream and no dataset image transforms.")
        if dataset.delta_indices is None or list(dataset.delta_indices.get(IMAGE, [])) != [-1, 0]:
            raise ValueError("Expected the original two-frame observation history.")
        starts = dataset.episode_data_index["from"].tolist()
        ends = dataset.episode_data_index["to"].tolist()
        spans = list(zip(starts, ends, strict=True))
        sources, plan = make_schedule(spans, len(dataset))
        audit = audit_and_attach(dataset, spans, sources, plan, counts)
        n_dropped = BURST_LENGTH * sum(len(e["burst_starts"]) for e in plan)
        root = Path(cfg.output_dir)
        root.mkdir(parents=True, exist_ok=True)
        summary = {
            "status": "preflight_passed",
            "dataset": dataset.repo_id,
            "burst_length": BURST_LENGTH,
            "target_frame_fraction": DROP_FRACTION,
            "warmup_frames": WARMUP,
            "training_mask_seed_base": MASK_SEED_BASE,
            "schedule": "one fixed independently seeded schedule per demonstration",
            "scheduled_missing_frames": n_dropped,
            "total_demonstration_frames": len(dataset),
            "scheduled_missing_fraction": n_dropped / len(dataset),
            "audit": audit,
            "episodes": plan,
        }
        summary_path = root / "burst10_training.json"
        write_json(summary_path, summary)
        step = cfg.offline.steps
        ckpt = root / "checkpoints" / f"{step:0{max(6, len(str(step)))}d}" / "pretrained_model"
        run.update(checkpoint=ckpt, summary=summary, summary_path=summary_path)
        logging.info(
            "Burst-10 preflight OK: held and recovered RGB; state/actions unchanged. "
            "Scheduled %d/%d demo frames (%.1f%%).",
            n_dropped, len(dataset), 100 * n_dropped / len(dataset),
        )
        return dataset

    upstream.make_dataset = make_augmented_dataset
    try:
        upstream.train()
    finally:
        upstream.make_dataset = native_make_dataset
    if not counts["held_rgb_slots"]:
        raise RuntimeError("No held RGB slots reached the training loader.")

    checkpoint = run["checkpoint"]
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "type" not in config:
        config["type"] = "diffusion"
        write_json(config_path, config)
    if PreTrainedConfig.from_pretrained(checkpoint).type != "diffusion":
        raise RuntimeError("The saved checkpoint is not a Diffusion Policy.")
    with safe_open(str(checkpoint / "model.safetensors"), framework="pt", device="cpu") as weights:
        n_tensors = len(weights.keys())
    run["summary"].update(
        status="finished",
        training_loader=counts,
        observed_held_rgb_fraction=counts["held_rgb_slots"] / counts["rgb_slots"],
        checkpoint=str(checkpoint),
    )
    write_json(run["summary_path"], run["summary"])
    logging.info(
        "B checkpoint ready: %s (%d tensors); held RGB slots %d/%d.",
        checkpoint, n_tensors, counts["held_rgb_slots"], counts["rgb_slots"],
    )


if __name__ == "__main__":
    main()
