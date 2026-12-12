#!/usr/bin/env python3
"""Export the original checkpoint and local Push-T demonstrations for C training."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def resolve_base(repo, configs, explicit=None):
    candidates = [Path(explicit).expanduser()] if explicit else []
    if not explicit:
        for cfg in configs.values():
            recorded = cfg.get("policy", {}).get("pretrained_path")
            if recorded:
                candidate = Path(recorded).expanduser()
                candidates.append(candidate if candidate.is_absolute() else repo / candidate)
        candidates.extend([repo.parent / "checkpoints/diffusion_pusht",
                           repo / "checkpoints/diffusion_pusht"])
    for candidate in candidates:
        if (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file():
            return candidate.resolve()
    raise FileNotFoundError("Original pretrained checkpoint not found. Pass --base-checkpoint /actual/path.")


def build_bundle(repo, runs, output=None, base_checkpoint=None, dataset_root=None):
    repo, runs = Path(repo).resolve(), Path(runs).expanduser().resolve()
    if not (repo / "lerobot/scripts/train.py").is_file():
        raise FileNotFoundError("Run this script from the original LeRobot repository.")
    checkpoints = {
        "A": runs / "midterm_A_clean_1k/checkpoints/001000/pretrained_model",
        "B": runs / "midterm_B_burst10_1k/checkpoints/001000/pretrained_model",
    }
    configs = {}
    files = {}
    reference = {}
    for label, checkpoint in checkpoints.items():
        config_path = checkpoint / "train_config.json"
        if not config_path.is_file() or not (checkpoint / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing {label} training checkpoint: {checkpoint}")
        configs[label] = json.loads(config_path.read_text())
        reference[label] = {"weights_sha256": digest(checkpoint / "model.safetensors"),
                            "train_config_sha256": digest(config_path)}
        files[f"reference/{label}_train_config.json"] = config_path
    for field in ("batch_size", "seed", "num_workers", "use_amp", "offline", "optimizer", "scheduler"):
        if configs["A"].get(field) != configs["B"].get(field):
            raise ValueError(f"A/B training settings differ for {field}; inspect before matching C.")
    if configs["B"]["dataset"]["repo_id"] != "lerobot/pusht":
        raise ValueError("The B checkpoint did not use the expected Push-T dataset.")
    base = resolve_base(repo, configs, base_checkpoint)
    base_hash = digest(base / "model.safetensors")
    if base_hash in {record["weights_sha256"] for record in reference.values()}:
        raise ValueError("C must start from the original checkpoint, not a fine-tuned A/B checkpoint.")
    for name in ("config.json", "model.safetensors", "train_config.json"):
        if (base / name).is_file():
            files["original_model/" + name] = base / name

    cache = Path(os.environ.get("LEROBOT_HOME", "~/.cache/huggingface/lerobot")).expanduser()
    candidates = ([Path(dataset_root).expanduser()] if dataset_root else
                  [repo.parent / "data_cache/lerobot_v20_cd72c6f/lerobot/pusht",
                   cache / "lerobot/pusht"])
    data = next((path.resolve() for path in candidates if (path / "meta/info.json").is_file()),
                candidates[0].resolve())
    info_path = data / "meta/info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Local dataset not found at {data}. Pass --dataset-root /actual/path.")
    info = json.loads(info_path.read_text())
    if (info["total_episodes"], info["total_frames"]) != (206, 25650):
        raise ValueError("Expected the same 206 demonstrations / 25,650 frames used by A/B.")
    if info["features"]["observation.image"]["dtype"] != "video":
        raise ValueError("Expected the original video-backed Push-T dataset.")
    for path in sorted((data / "meta").rglob("*")):
        if path.is_file() and path.suffix in {".json", ".jsonl"}:
            files["training_data/lerobot/pusht/" + path.relative_to(data).as_posix()] = path
    chunks = info["chunks_size"]
    for episode in range(info["total_episodes"]):
        values = {"episode_chunk": episode // chunks, "episode_index": episode,
                  "video_key": "observation.image"}
        for template in (info["data_path"], info["video_path"]):
            relative = Path(template.format(**values))
            path = data / relative
            if not path.is_file() or not path.resolve().is_relative_to(data):
                raise FileNotFoundError(f"Missing or external dataset file: {path}")
            files["training_data/lerobot/pusht/" + relative.as_posix()] = path
    b_plan = checkpoints["B"].parents[2] / "burst10_training.json"
    if b_plan.is_file():
        files["reference/B_burst10_training.json"] = b_plan
    b_source = repo / "train_pusht_burst.py"
    if b_source.is_file():
        files["reference/train_pusht_burst.py"] = b_source

    if output is None:
        output = Path(tempfile.mkdtemp(prefix="pusht_c_export_")) / "pusht_c_training_assets.zip"
    else:
        output = Path(output).expanduser().resolve()
    visible = repo / "pusht_c_training_assets.zip"
    if output.exists():
        raise FileExistsError(f"Choose a new output filename: {output}")
    if visible != output and (visible.exists() or visible.is_symlink()):
        raise FileExistsError(f"Download the existing export first, or remove only its old link: {visible}")
    manifest = {
        "format": "pusht_c_training_assets_v1",
        "original_weights_sha256": base_hash,
        "ab_reference": reference,
        "dataset": {"repo_id": "lerobot/pusht", "episodes": info["total_episodes"],
                    "frames": info["total_frames"], "fps": info["fps"]},
        "files": {name: {"sha256": digest(path), "bytes": path.stat().st_size}
                  for name, path in files.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.tmp")
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=1) as archive:
            for name, path in files.items():
                archive.write(path, name)
            archive.writestr("c_training_manifest.json", json.dumps(manifest, indent=2) + "\n")
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    if visible != output:
        visible.symlink_to(output)
    print(f"Exported {len(files)} files: {output}")
    print(f"Size: {output.stat().st_size / 1024**2:.1f} MiB")
    print(f"Download from the Jupyter file browser: {visible}")
    print("Upload to Google Drive: MyDrive/PushT_Project/pusht_c_training_assets.zip")
    print("The archive is in temporary storage. Finish downloading before restarting DataHub.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--runs", type=Path, default=Path(
        os.environ.get("PUSH_RUNS") or str(Path.home() / "pusht_runs")))
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build_bundle(args.repo, args.runs, args.output, args.base_checkpoint, args.dataset_root)


if __name__ == "__main__":
    main()
