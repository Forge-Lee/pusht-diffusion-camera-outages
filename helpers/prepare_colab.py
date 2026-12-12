#!/usr/bin/env python3
"""Verify and unpack the DataHub export, then restore its Python dependencies."""

import argparse
import ctypes.util
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def unpack_assets(archive_path, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("assets_manifest.json"))
        if manifest["format"] != "pusht_colab_assets_v1":
            raise ValueError("Unexpected archive format.")
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Archive contains an unsafe path.")
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive contains a symlink.")
        for name in ["environment.json", "portable_requirements.txt", "assets_manifest.json"]:
            archive.extract(name, destination)
        for name, record in manifest["files"].items():
            target = destination / name
            if target.is_file() and target.stat().st_size == record["bytes"] and digest(target) == record["sha256"]:
                continue
            archive.extract(name, destination)
            if digest(target) != record["sha256"]:
                raise ValueError(f"Checksum mismatch: {name}")
    for label, record in manifest["models"].items():
        config_path = destination / record["directory"] / "config.json"
        config = json.loads(config_path.read_text())
        if "type" not in config:
            config["type"] = "diffusion"
            config_path.write_text(json.dumps(config, indent=2) + "\n")
        if config["type"] != "diffusion":
            raise ValueError(f"{label}: wrong policy type.")
        steps = config.get("num_inference_steps") or config.get("num_train_timesteps")
        if steps != 100 or config.get("n_action_steps") != 8 or config.get("n_obs_steps") != 2:
            raise ValueError(f"{label}: unexpected inference/history settings; inspect config before running.")
    print("Source and model checksums verified; observation and sampling settings retained.", flush=True)
    return manifest


def restore_environment(assets, venv):
    environment = json.loads((assets / "environment.json").read_text())
    version = environment["python_major_minor"]
    if version not in {"3.10", "3.11", "3.12"}:
        raise ValueError(f"Legacy LeRobot requires Python 3.10--3.12; recorded {version}.")
    if ctypes.util.find_library("GL") is None:
        subprocess.run(["apt-get", "-qq", "update"], check=True)
        subprocess.run(["apt-get", "-qq", "install", "-y", "libgl1", "libegl1"], check=True)
    if not shutil.which("uv"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv was installed but is not on PATH.")
    python = venv / "bin/python"
    if not python.is_file():
        subprocess.run([uv, "venv", "--python", version, "--managed-python", str(venv)], check=True)
    current = subprocess.check_output([str(python), "-c",
        "import sys; print(str(sys.version_info.major)+'.'+str(sys.version_info.minor))"], text=True).strip()
    if current != version:
        raise RuntimeError("The existing isolated environment uses a different Python version.")
    requirements = assets / "portable_requirements.txt"
    requested = hashlib.sha256(requirements.read_bytes()).hexdigest()
    marker = venv / "pusht_requirements.sha256"
    if not marker.is_file() or marker.read_text().strip() != requested:
        subprocess.run([uv, "pip", "install", "--python", str(python),
                        "-r", str(requirements)], check=True)
        marker.write_text(requested + "\n")
    print(f"Isolated Python ready: {python}", flush=True)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--venv", type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError(f"Upload the DataHub archive to Drive first: {args.archive}")
    unpack_assets(args.archive, args.assets)
    restore_environment(args.assets, args.venv)


if __name__ == "__main__":
    main()
