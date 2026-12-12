#!/usr/bin/env python3
"""Evaluate only C, reuse completed A/B controls, and save paired comparisons."""

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import run_colab_experiments as control


def validate_baseline(directory, assets, runtime, seeds, allow_gpu_change=False):
    directory, assets = Path(directory), Path(assets)
    experiment = json.loads((directory / "experiment.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    specification = experiment["specification"]
    if experiment["experiment_hash"] != control.digest_object(specification):
        raise ValueError("The A/B experiment fingerprint is inconsistent.")
    expected = {"protocol": control.PROTOCOL, "start": 16, "length": 60, "horizon": 300,
                "sampling_steps": 100, "amp": False, "action_steps": 8,
                "policy_seed_base": 20000, "loss_seed_base": 60000}
    if any(specification.get(key) != value for key, value in expected.items()):
        raise ValueError("The A/B reference uses a different evaluation protocol.")
    if summary["status"] != "complete" or summary["completed_episodes"] != summary["expected_episodes"]:
        raise ValueError("Finish the existing A/B run before reusing its controls.")
    if not set(seeds).issubset(specification["environment_seeds"]):
        raise ValueError("Some requested C seeds are missing from the completed A/B evaluation.")
    expected_runtime = specification["runtime"]
    different = [key for key, value in expected_runtime.items()
                 if key != "gpu" and runtime.get(key) != value]
    if different:
        raise ValueError("Keep A/B's core software and device settings: " + ", ".join(different))
    if runtime.get("gpu") != expected_runtime.get("gpu"):
        if not allow_gpu_change:
            raise ValueError("Use the same GPU model or explicitly pass --allow-gpu-change to reuse its results.")
        print(f"GPU change recorded: A/B used {expected_runtime.get('gpu')}; C uses {runtime.get('gpu')}. "
              "Reuse A/B without rerunning it. Cross-GPU numerical differences remain a limitation.", flush=True)
    manifest = json.loads((assets / "assets_manifest.json").read_text())
    if specification["source_files"] != manifest["files"]:
        raise ValueError("The A/B export or native source differs from the original evaluation.")
    helpers = Path(__file__).resolve().parent
    for name in ("run_fixed_outage.py", "support/eval_frame_loss.py", "support/run_deterministic.py"):
        if control.digest_file(helpers / name) != specification["helper_hashes"][name]:
            raise ValueError(f"The original outage evaluator changed: {name}")
    for label in ("A", "B"):
        checkpoint = assets / manifest["models"][label]["directory"]
        if control.digest_file(checkpoint / "model.safetensors") != specification["models"][label]["weights_sha256"]:
            raise ValueError("The transferred A/B checkpoints do not match the completed baseline.")
    records = {}
    rows = list(csv.DictReader(io.StringIO((directory / "per_episode.csv").read_text())))
    for row in rows:
        model, condition, seed = row["model"], row["condition"], int(row["env_seed"])
        key = (model, condition, seed)
        if key in records:
            raise ValueError("Duplicated A/B result row.")
        record = dict(row)
        for name in ("env_seed", "steps", "actual_missing_frames", "planned_missing_frames",
                     "peak_latest_image_age_at_replan", "stale_replans"):
            record[name] = int(row[name])
        for name in ("max_reward", "mean_latest_image_age_at_replan"):
            record[name] = float(row[name])
            if not math.isfinite(record[name]):
                raise ValueError("Non-finite baseline metric.")
        if row["success"] not in {"True", "False"}:
            raise ValueError("Invalid baseline success flag.")
        record["success"] = row["success"] == "True"
        records[key] = (record, None)
    expected_keys = {(m, c, s) for m, c in control.RUNS for s in specification["environment_seeds"]}
    if set(records) != expected_keys:
        raise ValueError("Baseline episode table is incomplete.")
    for table_row in summary["table"]:
        selected = [value[0] for (m, c, _), value in records.items() if f"{m}_{c}" == table_row["run"]]
        if len(selected) != table_row["episodes"] or sum(r["success"] for r in selected) != table_row["successes"]:
            raise ValueError("Baseline aggregate and per-episode table disagree.")
    print(f"A/B controls verified for {len(seeds)} paired seeds; no A/B rollout will be rerun.", flush=True)
    return {key: value for key, value in records.items() if key[2] in seeds}, experiment


def audit_c(read, condition, seed):
    from age_policy import AGE_CONFIG

    stats, trace = control.audit_result(read, "C", condition, seed)
    metadata = json.loads(read("age_conditioning.json"))
    if metadata["configuration"] != AGE_CONFIG or not metadata["age_inputs_match_trace"]:
        raise ValueError("C age configuration or input checks failed.")
    actual = [json.loads(line) for line in read("age_input_trace.jsonl").splitlines()]
    if len(actual) != len(trace):
        raise ValueError("C age input log is incomplete.")
    for row, reference in zip(actual, trace, strict=True):
        if any(row[key] != reference[key] for key in row):
            raise ValueError("C age inputs differ from the evaluator's acquisition timestamps.")
    return stats, trace


def cache_checkpoint(source, destination):
    """Read the large Drive model once rather than once per rollout."""
    source, destination = Path(source), Path(destination)
    required = ("model.safetensors", "config.json", "age_config.json")
    expected = {name: control.digest_file(source / name) for name in required}
    if all((destination / name).is_file() and control.digest_file(destination / name) == checksum
           for name, checksum in expected.items()):
        return destination
    stage = destination.with_name(destination.name + ".tmp")
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(source, stage)
    if any(control.digest_file(stage / name) != checksum for name, checksum in expected.items()):
        raise RuntimeError("The local C model cache failed verification.")
    if destination.exists():
        shutil.rmtree(destination)
    stage.replace(destination)
    return destination


def write_summary(results, directory, seeds, reference_hash, baseline_context=None):
    import numpy as np

    groups, raw = {}, []
    for (model, condition, seed), (stats, _) in sorted(results.items()):
        groups.setdefault(f"{model}_{condition}", {})[seed] = stats
        row = dict(stats)
        if baseline_context is not None:
            row["evaluation_gpu"] = (baseline_context["c_gpu"] if model == "C" else baseline_context["ab_gpu"])
        raw.append(row)
    table = []
    for name, values in groups.items():
        episodes = list(values.values())
        n = len(episodes)
        table.append({"run": name, "episodes": n, "successes": sum(e["success"] for e in episodes),
            "success_percent": 100 * sum(e["success"] for e in episodes) / n,
            "mean_max_reward": sum(e["max_reward"] for e in episodes) / n,
            "mean_missing_frames": sum(e["actual_missing_frames"] for e in episodes) / n,
            "zero_missing": sum(e["actual_missing_frames"] == 0 for e in episodes),
            "partial_missing": sum(0 < e["actual_missing_frames"] < 60 for e in episodes),
            "full_missing": sum(e["actual_missing_frames"] == 60 for e in episodes),
            "mean_peak_age_at_replan": sum(e["peak_latest_image_age_at_replan"] for e in episodes) / n,
            "mean_stale_replans": sum(e["stale_replans"] for e in episodes) / n})
        if baseline_context is not None:
            table[-1]["evaluation_gpu"] = (baseline_context["c_gpu"] if name.startswith("C_") else
                                           baseline_context["ab_gpu"])
    comparisons = {}
    pairs = [(f"{later}_minus_{earlier}_{condition}", f"{earlier}_{condition}", f"{later}_{condition}")
             for earlier, later in [("A", "B"), ("B", "C"), ("A", "C")]
             for condition in ("clean", "fixed60")]
    pairs += [(f"fixed60_minus_clean_{model}", f"{model}_clean", f"{model}_fixed60")
              for model in ("A", "B", "C")]
    for label, earlier, later in pairs:
        comparisons[label] = control.paired_delta(groups.get(earlier, {}), groups.get(later, {}))
    common = sorted(set(groups.get("C_clean", {})) & set(groups.get("C_fixed60", {})))
    interaction = {"n_pairs": len(common)}
    if common:
        changes = np.array([
            (int(groups["C_fixed60"][s]["success"]) - int(groups["B_fixed60"][s]["success"]))
            - (int(groups["C_clean"][s]["success"]) - int(groups["B_clean"][s]["success"]))
            for s in common])
        rng = np.random.default_rng(20261126)
        bootstrap = changes[rng.integers(0, len(common), size=(10000, len(common)))].mean(axis=1) * 100
        interaction.update(change_pp=float(changes.mean() * 100),
            paired_bootstrap_95_ci_pp=np.quantile(bootstrap, [0.025, 0.975]).tolist())
    completed_c = sum(key[0] == "C" for key in results)
    report = {"status": "complete" if completed_c == len(seeds) * 2 else "partial",
              "protocol": control.PROTOCOL, "baseline_experiment_hash": reference_hash,
              "requested_seeds": seeds, "completed_episodes": len(raw),
              "expected_episodes": len(seeds) * 6, "reused_ab_episodes": len(seeds) * 4,
              "completed_new_c_episodes": completed_c, "expected_new_c_episodes": len(seeds) * 2,
              "table": table, "paired_comparisons": comparisons,
              "C_minus_B_outage_gain_minus_clean_gain": interaction}
    if baseline_context is not None:
        report["baseline_context"] = baseline_context
    control.atomic_text(directory / "summary.json", json.dumps(report, indent=2) + "\n")
    for filename, rows in (("condition_summary.csv", table), ("per_episode.csv", raw)):
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        control.atomic_text(directory / filename, buffer.getvalue())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-assets", type=Path, required=True)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--persistent", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--first-seed", type=int, default=2000)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--video-seeds", default="2000")
    parser.add_argument("--allow-gpu-change", action="store_true",
                        help="Reuse existing A/B results on another GPU and record this comparison limitation.")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive.")
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    runtime = control.runtime_info(args.device)
    results, baseline = validate_baseline(
        args.baseline_results, args.ab_assets, runtime, seeds, args.allow_gpu_change)
    if args.check_only:
        print("Evaluation environment ready; no A/B reruns:", json.dumps(runtime), flush=True)
        return
    baseline_context = {"policy": "reuse_existing_ab", "ab_gpu": baseline["specification"]["runtime"].get("gpu"),
        "c_gpu": runtime.get("gpu"), "same_gpu": baseline["specification"]["runtime"].get("gpu") == runtime.get("gpu"),
        "ab_episodes_rerun": 0,
        "note": "A/B results are reused. Software, seeds and protocol match; a GPU change, if present, "
                "can introduce numerical differences. Same-GPU equivalence has not been established."}
    helpers = Path(__file__).resolve().parent
    checkpoint = args.persistent.resolve() / "C_pretrained_model"
    training = json.loads((checkpoint / "training_complete.json").read_text())
    weights = control.digest_file(checkpoint / "model.safetensors")
    if training["status"] != "complete" or weights != training["weights_sha256"]:
        raise ValueError("Complete and verify C training before evaluation.")
    config = json.loads((checkpoint / "config.json").read_text())
    if ((config.get("num_inference_steps") or config["num_train_timesteps"]) != 100
            or config["n_obs_steps"] != 2 or config["n_action_steps"] != 8 or config["horizon"] != 16):
        raise ValueError("C sampling or controller settings differ from A/B.")
    output = args.persistent.resolve() / "evaluation"
    work = args.work.resolve()
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    videos = [int(value) for value in args.video_seeds.split(",") if value.strip()]
    specification = {"protocol": control.PROTOCOL, "baseline_experiment_hash": baseline["experiment_hash"],
        "environment_seeds": seeds, "training_hash": training["training_hash"], "weights_sha256": weights,
        "effective_config_sha256": control.digest_file(checkpoint / "config.json"),
        "age_config_sha256": control.digest_file(checkpoint / "age_config.json"),
        "runtime": {k: v for k, v in runtime.items() if k != "python_full"}, "video_seeds": videos,
        "baseline_context": baseline_context,
        "code": {name: control.digest_file(helpers / name) for name in
                 ("run_c_experiments.py", "eval_c.py", "age_policy.py")}}
    experiment_hash = control.digest_object(specification)
    metadata_path = output / "experiment.json"
    if metadata_path.is_file() and json.loads(metadata_path.read_text())["experiment_hash"] != experiment_hash:
        raise RuntimeError("C evaluation code, weights, seeds or runtime changed. Use a new C RUN_NAME.")
    control.atomic_text(metadata_path, json.dumps({"experiment_hash": experiment_hash,
                        "specification": specification}, indent=2) + "\n")
    control.atomic_text(output / "runtime_details.json", json.dumps(runtime, indent=2) + "\n")
    control.atomic_text(output / "ab_reference_experiment.json", json.dumps(baseline, indent=2) + "\n")
    local_checkpoint = cache_checkpoint(checkpoint, work / "C_pretrained_model")
    env = {**os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1",
           "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy", "WANDB_MODE": "disabled"}
    repo = args.ab_assets.resolve() / "lerobot_repo"
    env["PYTHONPATH"] = str(repo) + os.pathsep + str(helpers) + os.pathsep + env.get("PYTHONPATH", "")
    report = write_summary(results, output, seeds, baseline["experiment_hash"], baseline_context)
    for seed in seeds:
        for condition in ("clean", "fixed60"):
            label = f"C_{condition}"
            destination = output / "episodes" / label / f"seed_{seed}.zip"
            previous = control.load_archive(destination, experiment_hash, "C", condition, seed)
            if previous is not None:
                with ZipFile(destination) as archive:
                    previous = audit_c(archive.read, condition, seed)
                print(f"[resume] {label}, seed {seed}", flush=True)
            else:
                directory = work / "episodes" / label / f"seed_{seed}"
                if directory.exists():
                    shutil.rmtree(directory)
                command = [sys.executable, str(helpers / "eval_c.py"),
                    "--condition=" + ("clean" if condition == "clean" else "fixed"),
                    "--outage-start=16", "--outage-length=60", "--policy.path=" + str(local_checkpoint),
                    "--env.type=pusht", "--env.episode_length=300", "--eval.n_episodes=1",
                    "--eval.batch_size=1", "--eval.use_async_envs=false", "--device=" + args.device,
                    "--use_amp=false", f"--seed={seed}", "--output_dir=" + str(directory)]
                if seed in videos:
                    command.append("--save-video")
                completed = sum(key[0] == "C" for key in results)
                print(f"[{completed+1}/{len(seeds)*2}] {label}, seed {seed}", flush=True)
                log = work / "logs" / label / f"seed_{seed}.log"
                try:
                    control.execute(command, repo, log, env, f"{label}, seed {seed}")
                    previous = audit_c(lambda name: (directory / name).read_bytes(), condition, seed)
                    if condition == "fixed60":
                        control.check_pre_outage(results[("C", "clean", seed)][1], previous[1], "C", seed)
                    shutil.copy2(log, directory / "console.log")
                    control.save_archive(directory, destination,
                        {"experiment_hash": experiment_hash, "stats": previous[0]})
                except BaseException:
                    if log.exists():
                        control.atomic_text(output / "failure_logs" / label / f"seed_{seed}.log",
                                            log.read_text(errors="replace"))
                    raise
                shutil.rmtree(directory)
            results[("C", condition, seed)] = previous
            if condition == "fixed60":
                control.check_pre_outage(results[("C", "clean", seed)][1], previous[1], "C", seed)
            report = write_summary(results, output, seeds, baseline["experiment_hash"], baseline_context)
            stats = previous[0]
            print(f"  success={stats['success']}, max_reward={stats['max_reward']:.4f}, "
                  f"steps={stats['steps']}, drops={stats['actual_missing_frames']}; saved to Drive.", flush=True)
    print("Completed C evaluation; A/B controls reused.", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
