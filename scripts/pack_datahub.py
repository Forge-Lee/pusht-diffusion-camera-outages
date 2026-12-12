#!/usr/bin/env python3
"""Export the current LeRobot source, A/B policies and dependency versions."""

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
from urllib.parse import urlparse
from zipfile import ZIP_DEFLATED, ZipFile


REQUIRED = [
    "torch", "torchvision", "numpy", "gymnasium", "gym-pusht", "pymunk",
    "diffusers", "datasets", "huggingface-hub", "draccus", "safetensors",
    "einops", "jsonlines", "termcolor", "imageio", "pillow", "packaging",
    "tqdm", "pyarrow",
]
OPTIONAL = [
    "scipy", "pygame", "imageio-ffmpeg", "av", "pyav", "wandb", "zarr",
    "numba", "h5py", "deepdiff", "rerun-sdk", "pandas", "pyyaml",
    "transformers", "tokenizers", "accelerate", "fsspec", "filelock",
    "pyserial", "mergedeep", "typing-inspect",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dependency(name):
    dist = metadata.distribution(name)
    version = dist.version
    spec = f"{name}=={version}"
    direct = dist.read_text("direct_url.json")
    if direct:
        direct = json.loads(direct)
        vcs = direct.get("vcs_info", {})
        parsed = urlparse(direct.get("url", ""))
        if (vcs.get("vcs") == "git" and vcs.get("commit_id")
                and parsed.scheme == "https" and not parsed.username
                and parsed.hostname in {"github.com", "gitlab.com"}):
            spec = f"{name} @ git+{direct['url']}@{vcs['commit_id']}"
    if name in {"torch", "torchvision"}:
        spec = f"{name}=={version.split('+')[0]}"
    return {"name": name, "version": version, "install_spec": spec}


def build_bundle(repo, checkpoints, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if not (repo / "lerobot/scripts/eval.py").is_file():
        raise FileNotFoundError("Run from the existing legacy LeRobot repository root.")
    if output.exists():
        raise FileExistsError(f"Choose a new --output path; already exists: {output}")
    versions, missing = {}, []
    for name in REQUIRED + OPTIONAL:
        try:
            versions[name] = dependency(name)
        except metadata.PackageNotFoundError:
            if name in REQUIRED:
                missing.append(name)
    if missing:
        raise RuntimeError("Activate the working LeRobot .venv first. Missing: " + ", ".join(missing))
    for name in ("opencv-python-headless", "opencv-python"):
        try:
            versions[name] = dependency(name)
            break
        except metadata.PackageNotFoundError:
            pass
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    seen = {canonicalize_name(name) for name in versions}
    queue = list(versions)
    while queue:
        name = queue.pop()
        for raw in metadata.requires(name) or []:
            requirement = Requirement(raw)
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            normalized = canonicalize_name(requirement.name)
            if normalized in seen:
                continue
            seen.add(normalized)
            try:
                versions[requirement.name] = dependency(requirement.name)
                queue.append(requirement.name)
            except metadata.PackageNotFoundError:
                pass

    skip = {"__pycache__", ".git", ".cache", ".venv", "node_modules"}
    files = {}
    for path in sorted((repo / "lerobot").rglob("*")):
        relative = path.relative_to(repo)
        if any(part in skip for part in relative.parts) or path.suffix in {".pyc", ".pyo"}:
            continue
        if path.is_file():
            if path.is_symlink() and not path.resolve().is_relative_to(repo):
                raise RuntimeError(f"Source symlink leaves the repository: {relative}")
            files["lerobot_repo/" + relative.as_posix()] = path
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        path = repo / name
        if path.is_file():
            files["lerobot_repo/" + name] = path

    model_records = {}
    for label, checkpoint in checkpoints.items():
        checkpoint = Path(checkpoint).expanduser().resolve()
        for name in ("config.json", "model.safetensors"):
            if not (checkpoint / name).is_file():
                raise FileNotFoundError(f"{label}: missing {checkpoint / name}")
        config = json.loads((checkpoint / "config.json").read_text())
        if config.get("type", "diffusion") != "diffusion":
            raise ValueError(f"{label}: expected a Diffusion Policy checkpoint.")
        model_records[label] = {
            "directory": f"models/{label}/pretrained_model",
            "weights_sha256": sha256(checkpoint / "model.safetensors"),
            "config_sha256": sha256(checkpoint / "config.json"),
        }
        for path in sorted(checkpoint.rglob("*")):
            rel = path.relative_to(checkpoint)
            if any(part in skip for part in rel.parts):
                continue
            if path.is_file():
                files[f"models/{label}/pretrained_model/" + rel.as_posix()] = path

    git = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                         capture_output=True, text=True)
    environment = {
        "python_version": platform.python_version(),
        "python_major_minor": ".".join(platform.python_version_tuple()[:2]),
        "platform": platform.platform(),
        "packages": versions,
        "note": "Torch build suffixes are recorded; installation uses the same base release.",
    }
    manifest = {
        "format": "pusht_colab_assets_v1",
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,
        "models": model_records,
        "files": {name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                  for name, path in files.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in files.items():
            archive.write(path, name)
        archive.writestr("environment.json", json.dumps(environment, indent=2) + "\n")
        archive.writestr("assets_manifest.json", json.dumps(manifest, indent=2) + "\n")
        archive.writestr("portable_requirements.txt", "\n".join(
            item["install_spec"] for item in versions.values()
            if not item["name"].lower().startswith("nvidia-")
            and item["name"].lower() != "triton") + "\n")
        freeze = subprocess.run(
            [os.sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
        archive.writestr("datahub_pip_freeze.txt", freeze.stdout)
    temporary.replace(output)
    print(f"Exported {len(files)} files to: {output}")
    print(f"Archive size: {output.stat().st_size / 1024**2:.1f} MiB")
    for label, record in model_records.items():
        print(f"{label} weights SHA256: {record['weights_sha256']}")
    print("Upload this archive to Google Drive: MyDrive/PushT_Project/")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--runs", type=Path, default=Path(
        os.environ.get("PUSH_RUNS") or os.environ.get("PUSHT_RUNS")
        or str(Path.home() / "pusht_runs")))
    parser.add_argument("--checkpoint-a", type=Path)
    parser.add_argument("--checkpoint-b", type=Path)
    parser.add_argument("--output", type=Path, default=Path("pusht_colab_assets.zip"))
    args = parser.parse_args()
    checkpoints = {
        "A": args.checkpoint_a or args.runs / "midterm_A_clean_1k/checkpoints/001000/pretrained_model",
        "B": args.checkpoint_b or args.runs / "midterm_B_burst10_1k/checkpoints/001000/pretrained_model",
    }
    build_bundle(args.repo, checkpoints, args.output)


if __name__ == "__main__":
    main()
