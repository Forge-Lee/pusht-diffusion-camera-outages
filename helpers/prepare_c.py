#!/usr/bin/env python3
"""Verify the additional original checkpoint and training-data export."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from prepare_colab import digest


def unpack_training(archive_path, destination, ab_assets):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    ab = json.loads((Path(ab_assets) / "assets_manifest.json").read_text())
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("c_training_manifest.json"))
        if manifest["format"] != "pusht_c_training_assets_v1":
            raise ValueError("Unexpected C training archive format.")
        for member in archive.infolist():
            if not (destination / member.filename).resolve().is_relative_to(destination):
                raise ValueError("Unsafe path in the training archive.")
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive symlinks are not accepted.")
        for label in ("A", "B"):
            if manifest["ab_reference"][label]["weights_sha256"] != ab["models"][label]["weights_sha256"]:
                raise ValueError("The training export refers to different A/B checkpoints.")
        for name, record in manifest["files"].items():
            target = destination / name
            if target.is_file() and target.stat().st_size == record["bytes"] and digest(target) == record["sha256"]:
                continue
            archive.extract(name, destination)
            if digest(target) != record["sha256"]:
                raise ValueError(f"Training export checksum failed: {name}")
        archive.extract("c_training_manifest.json", destination)
    config_path = destination / "original_model/config.json"
    config = json.loads(config_path.read_text())
    config.setdefault("type", "diffusion")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    b_config = json.loads((destination / "reference/B_train_config.json").read_text())["policy"]
    architectural = ("n_obs_steps", "n_action_steps", "horizon", "down_dims", "kernel_size", "n_groups",
                     "diffusion_step_embed_dim", "vision_backbone", "crop_shape", "use_group_norm",
                     "spatial_softmax_num_keypoints", "noise_scheduler_type", "num_train_timesteps")
    for key in architectural:
        if config.get(key) != b_config.get(key):
            raise ValueError(f"Original and fine-tuned policy architectures differ: {key}")
    print("Original weights, demonstrations and A/B training references verified.", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--ab-assets", type=Path, required=True)
    args = parser.parse_args()
    unpack_training(args.archive, args.destination, args.ab_assets)


if __name__ == "__main__":
    main()
