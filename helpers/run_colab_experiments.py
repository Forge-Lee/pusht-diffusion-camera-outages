#!/usr/bin/env python3
"""Run the complete paired A/B evaluation and resume from per-episode archives."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


PROTOCOL = "single_fixed_outage_v1"
START, LENGTH, HORIZON = 16, 60, 300
POLICY_SEED_BASE, LOSS_SEED_BASE = 20000, 60000
RUNS = [("A", "clean"), ("B", "clean"), ("A", "fixed60"), ("B", "fixed60")]


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def runtime_info(device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Select a GPU runtime in Colab before running the full batch.")
    names = ["torch", "torchvision", "numpy", "scipy", "gymnasium", "gym-pusht",
             "pymunk", "diffusers", "draccus", "safetensors", "datasets"]
    packages = {}
    for name in names:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_full": platform.python_version(),
        "packages": packages,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "cuda_build": torch.version.cuda,
    }


def audit_result(read, model, condition, seed):
    summary = json.loads(read("frame_loss_summary.json"))
    if len(summary["per_episode"]) != 1:
        raise ValueError("Expected one episode per resumable archive.")
    episode = summary["per_episode"][0]
    if episode["env_seed"] != seed or episode["policy_seed"] != POLICY_SEED_BASE + seed:
        raise ValueError("Environment or policy seed mismatch.")
    config = json.loads(read("fixed_outage_config.json"))
    if (config["protocol"] != PROTOCOL or config["outage_start_zero_based"] != START
            or config["outage_length"] != LENGTH
            or config["condition"] != ("clean" if condition == "clean" else "fixed")):
        raise ValueError("Fixed-outage configuration mismatch.")
    trace_name = Path(episode["trace"]).name
    trace = [json.loads(line) for line in read("frame_loss/" + trace_name).splitlines()]
    plan_name = trace_name.removesuffix(".trace.jsonl") + ".plan.json"
    plan = json.loads(read("frame_loss/" + plan_name))
    mask = [condition != "clean" and START <= t < START + LENGTH for t in range(HORIZON)]
    if plan["horizon"] != HORIZON or plan["mask"] != mask:
        raise ValueError("Saved mask differs from the intended 300-step schedule.")
    if not 1 <= len(trace) <= HORIZON or len(trace) != episode["steps"]:
        raise ValueError("Invalid episode/trace length.")
    for t, row in enumerate(trace):
        age = t - START + 1 if mask[t] else 0
        if row["step"] != t or row["dropped"] != mask[t] or row["image_age"] != age:
            raise ValueError(f"Mask or image-age mismatch at step {t}.")
    missing = sum(row["dropped"] for row in trace)
    if missing != episode["actual_missing_frames"] or episode["planned_missing_frames"] != sum(mask):
        raise ValueError("Exposure summary does not match the trace.")
    peak = max(row["reward"] for row in trace)
    if not math.isfinite(peak) or abs(peak - episode["max_normalized_reward"]) > 1e-10:
        raise ValueError("Reward summary does not match the trace.")
    native = json.loads(read("eval_info.json"))["per_episode"][0]
    if (native["seed"] != seed or bool(native["success"]) != bool(episode["success"])
            or abs(native["max_reward"] - peak) > 1e-8):
        raise ValueError("Native evaluation result and frame-loss summary disagree.")
    deterministic = json.loads(read("determinism_config.json"))
    if (not deterministic["deterministic_algorithms"]
            or deterministic["cudnn_benchmark"]
            or deterministic["matmul_allow_tf32"]):
        raise ValueError("Unexpected deterministic/precision settings.")
    replan_ages = [row["image_age"] for row in trace if row["replanning"]]
    if not replan_ages:
        raise ValueError("The trace contains no replanning step.")
    stats = {
        "model": model, "condition": condition, "env_seed": seed,
        "success": bool(episode["success"]), "max_reward": peak,
        "steps": len(trace), "actual_missing_frames": missing,
        "planned_missing_frames": sum(mask),
        "peak_latest_image_age_at_replan": max(replan_ages, default=0),
        "mean_latest_image_age_at_replan": sum(replan_ages) / len(replan_ages),
        "stale_replans": sum(age > 0 for age in replan_ages),
    }
    return stats, trace


def load_archive(path, experiment_hash, model, condition, seed):
    if not path.is_file():
        return None
    try:
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise BadZipFile("CRC check failed")
            record = json.loads(archive.read("completed.json"))
            if record["experiment_hash"] != experiment_hash:
                raise RuntimeError("Archive belongs to a different experiment; use a new run directory.")
            stats, trace = audit_result(archive.read, model, condition, seed)
            if stats != record["stats"]:
                raise ValueError("Archive metadata disagrees with its trace.")
            return stats, trace
    except (BadZipFile, KeyError, ValueError, json.JSONDecodeError, EOFError) as error:
        backup = path.with_name(path.name + f".invalid_{time.time_ns()}")
        path.replace(backup)
        print(f"Saved an incomplete/corrupt archive as {backup.name}; rerunning it. Reason: {error}", flush=True)
        return None


def save_archive(directory, destination, record):
    atomic_text(directory / "completed.json", json.dumps(record, indent=2) + "\n")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory).as_posix())
    with ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Failed to verify the episode archive.")
    temp.replace(destination)


def check_pre_outage(clean, outage, model, seed):
    common = min(START, len(clean), len(outage))
    for t in range(common):
        if clean[t]["action"] != outage[t]["action"]:
            raise RuntimeError(f"Pre-outage actions differ: {model}, seed {seed}, step {t}. "
                               "Do not interpret paired performance until this is resolved.")


def paired_delta(first, second):
    import numpy as np

    seeds = sorted(set(first) & set(second))
    if not seeds:
        return {"n_pairs": 0}
    changes = np.array([int(second[s]["success"]) - int(first[s]["success"]) for s in seeds])
    rng = np.random.default_rng(20261126)
    bootstrap = changes[rng.integers(0, len(seeds), size=(10000, len(seeds)))].mean(axis=1) * 100
    return {
        "n_pairs": len(seeds), "change_pp": float(changes.mean() * 100),
        "paired_bootstrap_95_ci_pp": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "failure_to_success": [s for s, d in zip(seeds, changes) if d == 1],
        "success_to_failure": [s for s, d in zip(seeds, changes) if d == -1],
    }


def write_summary(results, output, requested_seeds):
    grouped, raw = {}, []
    for (model, condition, seed), (stats, _) in sorted(results.items()):
        if seed in requested_seeds:
            grouped.setdefault(f"{model}_{condition}", {})[seed] = stats
            raw.append(stats)
    rows = []
    for name, values in grouped.items():
        episodes = list(values.values())
        n = len(episodes)
        rows.append({
            "run": name, "episodes": n, "successes": sum(e["success"] for e in episodes),
            "success_percent": 100 * sum(e["success"] for e in episodes) / n,
            "mean_max_reward": sum(e["max_reward"] for e in episodes) / n,
            "mean_missing_frames": sum(e["actual_missing_frames"] for e in episodes) / n,
            "zero_missing": sum(e["actual_missing_frames"] == 0 for e in episodes),
            "partial_missing": sum(0 < e["actual_missing_frames"] < LENGTH for e in episodes),
            "full_missing": sum(e["actual_missing_frames"] == LENGTH for e in episodes),
            "mean_peak_age_at_replan": sum(e["peak_latest_image_age_at_replan"] for e in episodes) / n,
            "mean_stale_replans": sum(e["stale_replans"] for e in episodes) / n,
        })
    comparisons = {}
    for label, first, second in [
        ("B_minus_A_clean", "A_clean", "B_clean"),
        ("B_minus_A_fixed60", "A_fixed60", "B_fixed60"),
        ("fixed60_minus_clean_A", "A_clean", "A_fixed60"),
        ("fixed60_minus_clean_B", "B_clean", "B_fixed60"),
    ]:
        comparisons[label] = paired_delta(grouped.get(first, {}), grouped.get(second, {}))
    complete = len(raw) == len(requested_seeds) * len(RUNS)
    report = {"status": "complete" if complete else "partial",
              "protocol": PROTOCOL, "requested_seeds": requested_seeds,
              "completed_episodes": len(raw), "expected_episodes": len(requested_seeds) * len(RUNS),
              "table": rows, "paired_comparisons": comparisons}
    atomic_text(output / "summary.json", json.dumps(report, indent=2) + "\n")
    for filename, data in [("per_episode.csv", raw), ("condition_summary.csv", rows)]:
        if data:
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
            atomic_text(output / filename, buffer.getvalue())
    return report


def execute(command, cwd, log_path, env, label):
    started = time.monotonic()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        last = started
        try:
            while process.poll() is None:
                time.sleep(1)
                now = time.monotonic()
                if now - last >= 20:
                    print(f"  {label}: still running, {now-started:.0f}s; log: {log_path}", flush=True)
                    last = now
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if process.returncode:
        print("\n".join(log_path.read_text(errors="replace").splitlines()[-65:]), flush=True)
        raise RuntimeError(f"{label} exited with code {process.returncode}; see the log above.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--first-seed", type=int, default=2000)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--video-seeds", default="2000")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive.")
    helpers = Path(__file__).resolve().parent
    assets, persistent, work = args.assets.resolve(), args.results.resolve(), args.work.resolve()
    persistent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    runtime = runtime_info(args.device)
    manifest = json.loads((assets / "assets_manifest.json").read_text())
    models = {}
    for model in ("A", "B"):
        path = assets / manifest["models"][model]["directory"]
        config = json.loads((path / "config.json").read_text())
        steps = config.get("num_inference_steps") or config["num_train_timesteps"]
        if steps != 100:
            raise RuntimeError("Keep 100 denoising steps in this experiment.")
        models[model] = {
            "weights_sha256": digest_file(path / "model.safetensors"),
            "effective_config_sha256": digest_file(path / "config.json"),
        }
        if models[model]["weights_sha256"] != manifest["models"][model]["weights_sha256"]:
            raise RuntimeError(f"{model}: transferred model weights do not match the export.")
    videos = [int(x) for x in args.video_seeds.split(",") if x.strip()]
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    helper_hashes = {p.relative_to(helpers).as_posix(): digest_file(p)
                     for p in [helpers / "run_fixed_outage.py",
                               helpers / "support/eval_frame_loss.py",
                               helpers / "support/run_deterministic.py", Path(__file__).resolve()]}
    fingerprint_runtime = {k: v for k, v in runtime.items() if k != "python_full"}
    specification = {
        "protocol": PROTOCOL, "start": START, "length": LENGTH, "horizon": HORIZON,
        "sampling_steps": 100, "amp": False, "action_steps": 8,
        "policy_seed_base": POLICY_SEED_BASE, "loss_seed_base": LOSS_SEED_BASE,
        "environment_seeds": seeds, "models": models, "runtime": fingerprint_runtime,
        "source_files": manifest["files"], "helper_hashes": helper_hashes,
        "video_seeds": videos,
    }
    experiment_hash = digest_object(specification)
    manifest_path = persistent / "experiment.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text())
        if old["experiment_hash"] != experiment_hash:
            raise RuntimeError("This run directory has different seeds, weights, code, runtime or GPU type. "
                               "Use a new RUN_NAME; do not pool incompatible results.")
    else:
        atomic_text(manifest_path, json.dumps(
            {"experiment_hash": experiment_hash, "specification": specification}, indent=2) + "\n")
    atomic_text(persistent / "runtime_details.json", json.dumps(runtime, indent=2) + "\n")
    installed = sorted(f"{dist.metadata['Name']}=={dist.version}"
                       for dist in metadata.distributions() if dist.metadata.get("Name"))
    atomic_text(persistent / "colab_installed_versions.txt", "\n".join(installed) + "\n")

    env = {**os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "SDL_VIDEODRIVER": "dummy",
           "SDL_AUDIODRIVER": "dummy", "PYGAME_HIDE_SUPPORT_PROMPT": "1",
           "WANDB_MODE": "disabled", "HF_HUB_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false"}
    repo = assets / "lerobot_repo"
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    results = {}
    for seed in seeds:
        for model, condition in RUNS:
            label = f"{model}_{condition}"
            destination = persistent / "episodes" / label / f"seed_{seed}.zip"
            previous = load_archive(destination, experiment_hash, model, condition, seed)
            if previous is None:
                directory = work / "episodes" / label / f"seed_{seed}"
                if directory.exists():
                    shutil.rmtree(directory)
                command = [
                    sys.executable, str(helpers / "run_fixed_outage.py"),
                    "--condition=" + ("clean" if condition == "clean" else "fixed"),
                    f"--outage-start={START}", f"--outage-length={LENGTH}",
                    "--policy.path=" + str(assets / manifest["models"][model]["directory"]),
                    "--env.type=pusht", f"--env.episode_length={HORIZON}",
                    "--eval.n_episodes=1", "--eval.batch_size=1", "--eval.use_async_envs=false",
                    "--device=" + args.device, "--use_amp=false", f"--seed={seed}",
                    "--output_dir=" + str(directory),
                ]
                if seed in videos:
                    command.append("--save-video")
                log_path = work / "logs" / label / f"seed_{seed}.log"
                print(f"[{len(results)+1}/{len(seeds)*len(RUNS)}] {label}, seed {seed}", flush=True)
                try:
                    execute(command, repo, log_path, env, f"{label}, seed {seed}")
                    previous = audit_result(
                        lambda name: (directory / name).read_bytes(), model, condition, seed)
                    shutil.copy2(log_path, directory / "console.log")
                    record = {"experiment_hash": experiment_hash, "stats": previous[0]}
                    save_archive(directory, destination, record)
                except BaseException:
                    if log_path.exists():
                        failure_log = persistent / "failure_logs" / label / f"seed_{seed}.log"
                        atomic_text(failure_log, log_path.read_text(errors="replace"))
                    raise
                shutil.rmtree(directory)
            else:
                print(f"[resume] {label}, seed {seed}", flush=True)
            results[model, condition, seed] = previous
            if condition == "fixed60":
                clean = results.get((model, "clean", seed))
                if clean:
                    check_pre_outage(clean[1], previous[1], model, seed)
            report = write_summary(results, persistent, seeds)
            s = previous[0]
            print(f"  success={s['success']}, max_reward={s['max_reward']:.4f}, "
                  f"steps={s['steps']}, drops={s['actual_missing_frames']}; saved to Drive.", flush=True)
    print("\nCompleted all requested episodes.", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
