#!/usr/bin/env python3
"""Fine-tune C with B's recorded budget and augmentation; retain one final model."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys

from run_colab_experiments import atomic_text, digest_file, digest_object, runtime_info


def initialization_check(policy, dataset, base_checkpoint, device):
    import numpy as np
    import torch
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from age_policy import AGE_KEY

    python_state, numpy_state = random.getstate(), np.random.get_state()
    cuda_devices = list(range(torch.cuda.device_count())) if device == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            sample = dataset[0]
            batch = {key: value.unsqueeze(0).to(device) for key, value in sample.items()
                     if isinstance(value, torch.Tensor)}
            policy.eval()
            normalized = policy.normalize_inputs(batch)
            normalized["observation.images"] = torch.stack(
                [normalized[key] for key in policy.config.image_features], dim=-4)
            base = DiffusionPolicy.from_pretrained(
                base_checkpoint, config=copy.deepcopy(policy.config), map_location=device)
            original_condition = base.diffusion._prepare_global_conditioning(normalized)
            age_condition = policy.diffusion._prepare_global_conditioning(normalized)
            shared_difference = (original_condition - age_condition[:, :original_condition.shape[1]]).abs().max().item()
            if not torch.allclose(original_condition, age_condition[:, :original_condition.shape[1]], atol=1e-5, rtol=1e-5):
                raise RuntimeError("C altered the shared visual/state conditioning before training.")
            noisy = torch.randn(1, policy.config.horizon, 2, device=device)
            diffusion_step = torch.full((1,), 37, dtype=torch.long, device=device)
            original_prediction = base.diffusion.unet(noisy, diffusion_step, original_condition)
            c_prediction = policy.diffusion.unet(noisy, diffusion_step, age_condition)
            maximum = (original_prediction - c_prediction).abs().max().item()
            if not torch.allclose(original_prediction, c_prediction, atol=1e-5, rtol=1e-5):
                raise RuntimeError(f"Zero-initialized C does not preserve the original denoiser: {maximum}")
            normalized[AGE_KEY] = torch.full_like(normalized[AGE_KEY], 61)
            changed = policy.diffusion.unet(
                noisy, diffusion_step, policy.diffusion._prepare_global_conditioning(normalized))
            if not torch.allclose(c_prediction, changed, atol=1e-5, rtol=1e-5):
                raise RuntimeError("The initially zero age projections changed the pretrained output.")
            del base
            return {"shared_conditioning_max_abs_difference": shared_difference,
                    "denoiser_max_abs_difference": maximum,
                    "initial_age_projection_ignored": True}
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if device == "cuda":
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-assets", type=Path, required=True)
    parser.add_argument("--training-assets", type=Path, required=True)
    parser.add_argument("--persistent", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--arm", choices=["B","C"], required=True)
    parser.add_argument("--training-seed", choices=[3002,3003], type=int, required=True)
    args = parser.parse_args()
    arm = args.arm
    training_assets = args.training_assets.resolve()
    persistent = args.persistent.resolve()
    work = args.work.resolve()
    persistent.mkdir(parents=True, exist_ok=True)
    os.environ["LEROBOT_HOME"] = str(training_assets / "training_data")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "disabled"

    import torch
    from age_policy import AGE_CONFIG, install_policy_class
    from age_dataset import make_augmented_dataset
    from lerobot.common.policies import factory
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.scripts import train as upstream

    manifest = json.loads((training_assets / "c_training_manifest.json").read_text())
    ab_manifest = json.loads((args.ab_assets / "assets_manifest.json").read_text())
    base = training_assets / "original_model"
    if digest_file(base / "model.safetensors") != manifest["original_weights_sha256"]:
        raise ValueError("Original model changed after export.")
    settings = json.loads((training_assets / "reference/B_train_config.json").read_text())
    if (settings["seed"],settings["offline"]["steps"],settings["batch_size"]) != (3001,1000,4):
        raise ValueError("Unexpected reference budget/seed")
    settings["seed"] = args.training_seed
    settings.update(output_dir=str(work), job_name=arm + "_burst10_replication", resume=False,
                    device=args.device, eval_freq=0, log_freq=100,
                    save_freq=settings["offline"]["steps"], save_checkpoint=True,
                    use_policy_training_preset=False)
    settings["dataset"]["local_files_only"] = True
    settings["policy"]["type"] = "diffusion"
    settings["policy"].pop("pretrained_path", None)
    settings["wandb"]["enable"] = False
    if settings["num_workers"] != 0 or settings["use_amp"] or settings["online"]["steps"]:
        raise ValueError("Expected the original single-worker, FP32 offline training control.")
    runtime = runtime_info(args.device)
    helpers = Path(__file__).resolve().parent
    code = {name: digest_file(helpers / name) for name in
            ("train_pair.py", "age_policy.py", "age_dataset.py", "support/train_pusht_burst.py")}
    portable_settings = copy.deepcopy(settings)
    portable_settings["output_dir"] = "LOCAL_TRAINING_DIRECTORY"
    portable_settings["policy"]["pretrained_path"] = "EXPORTED_ORIGINAL_CHECKPOINT"
    specification = {"method": arm + "_burst10_replication_v1", "age": AGE_CONFIG,
                     "settings": portable_settings, "training_export": manifest,
                     "native_source_files": ab_manifest["files"], "code": code,
                     "runtime": {k: v for k, v in runtime.items() if k != "python_full"}}
    training_hash = digest_object(specification)
    destination = persistent / (arm + "_pretrained_model")
    complete_path = destination / "training_complete.json"
    if complete_path.is_file():
        record = json.loads(complete_path.read_text())
        if record["training_hash"] != training_hash:
            raise RuntimeError("C training settings, code or runtime changed. Use a new C RUN_NAME.")
        if digest_file(destination / "model.safetensors") != record["weights_sha256"]:
            raise RuntimeError("The saved C checkpoint is incomplete or corrupted.")
        print("Completed training found; reusing:", destination, flush=True)
        return
    if destination.exists():
        raise RuntimeError("An incomplete final C directory exists. Preserve it and choose a new RUN_NAME.")
    if work.exists():
        shutil.rmtree(work)
    config_path = persistent / "c_train_config.json"
    atomic_text(config_path, json.dumps(settings, indent=2) + "\n")
    cfg = TrainPipelineConfig.from_pretrained(config_path)
    cfg.policy.pretrained_path = base
    native_make_dataset, native_make_policy = upstream.make_dataset, upstream.make_policy
    native_update, native_save = upstream.update_policy, upstream.Logger.save_checkpoint
    original_class = install_policy_class() if arm == "C" else factory.get_policy_class
    captured = {"updates": 0}
    b_plan_path = training_assets / "reference/B_burst10_training.json"
    b_plan = json.loads(b_plan_path.read_text()) if b_plan_path.is_file() else None

    def make_dataset(config):
        original = native_make_dataset(config)
        wrapped, summary, counts, rgb_counts = make_augmented_dataset(original, b_plan)
        if original.num_frames != manifest["dataset"]["frames"]:
            raise RuntimeError("Training frame count differs from the exported dataset.")
        captured.update(dataset=wrapped, augmentation=summary, counts=counts, rgb_counts=rgb_counts)
        # One digest over the order actually requested by the single-worker loader.
        from age_policy import AGE_KEY
        import hashlib
        from torch.utils.data import Dataset
        order = hashlib.sha256()
        class PairedExamples(Dataset):
            def __init__(self, dataset):
                self.wrapped = dataset
            def __getattr__(self, key):
                return getattr(self.wrapped, key)
            def __len__(self): return len(self.wrapped)
            def __getitem__(self, index):
                order.update(int(index).to_bytes(8,"little"))
                captured["n_samples"] += 1
                item = self.wrapped[index]
                return item if arm == "C" else {k:v for k,v in item.items() if k != AGE_KEY}
        captured.update(order=order, n_samples=0)
        print("B-matched RGB augmentation and two-slot age checks passed.", flush=True)
        return PairedExamples(wrapped)

    def make_policy(*call_args, **kwargs):
        policy = native_make_policy(*call_args, **kwargs)
        if arm == "C":
            captured["initialization"] = initialization_check(policy, captured["dataset"], base, args.device)
            captured["initial_age_encoder"] = {k:v.detach().cpu().clone() for k,v in policy.diffusion.age_encoder.state_dict().items()}
        for counts in (captured["counts"], captured["rgb_counts"]):
            for key in counts: counts[key] = 0
        # C constructs extra modules. Reset after construction to synchronize the minibatch RNG.
        import numpy as np
        random.seed(args.training_seed)
        np.random.seed(args.training_seed)
        torch.manual_seed(args.training_seed)
        torch.cuda.manual_seed_all(args.training_seed)
        captured["policy"] = policy
        return policy

    def update_policy(*call_args, **kwargs):
        info = native_update(*call_args, **kwargs)
        if not math.isfinite(info["loss"]) or not math.isfinite(info["grad_norm"]):
            raise RuntimeError("Non-finite C training loss or gradients.")
        captured["updates"] += 1
        with (work / "training_metrics.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": captured["updates"], "loss": info["loss"],
                                     "grad_norm": info["grad_norm"], "lr": info["lr"]}) + "\n")
        return info

    def save_final(logger, step, identifier, policy, optimizer, lr_scheduler):
        if step != cfg.offline.steps:
            return
        folder = work / "checkpoints" / identifier / "pretrained_model"
        folder.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(folder)
        cfg._save_pretrained(folder)
        captured["local_checkpoint"] = folder

    upstream.make_dataset, upstream.make_policy = make_dataset, make_policy
    upstream.update_policy, upstream.Logger.save_checkpoint = update_policy, save_final
    previous_argv = sys.argv[:]
    sys.argv = [sys.argv[0]]
    upstream.init_logging()
    try:
        upstream.train(cfg)
    finally:
        upstream.make_dataset, upstream.make_policy = native_make_dataset, native_make_policy
        upstream.update_policy, upstream.Logger.save_checkpoint = native_update, native_save
        factory.get_policy_class = original_class
        sys.argv = previous_argv
    if captured["updates"] != cfg.offline.steps or not captured["rgb_counts"]["held_rgb_slots"]:
        raise RuntimeError("The recorded update budget or burst exposure was not reached.")
    policy = captured["policy"]
    maximum, changed = None, None
    if arm == "C":
        maximum = max(parameter.detach().abs().max().item() for name, parameter in policy.named_parameters()
                      if name.endswith(".age_weight"))
        changed = any(not torch.equal(value.detach().cpu(), captured["initial_age_encoder"][key])
                      for key, value in policy.diffusion.age_encoder.state_dict().items())
        if maximum == 0 or not changed:
            raise RuntimeError("The new age projections or age encoder did not learn during training.")
    local = captured["local_checkpoint"]
    config_file = local / "config.json"
    model_config = json.loads(config_file.read_text())
    model_config.setdefault("type", "diffusion")
    atomic_text(config_file,json.dumps(model_config,indent=2))
    if captured["n_samples"] != settings["batch_size"] * captured["updates"]:
        raise RuntimeError(f"Unexpected number of sample reads: {captured['n_samples']}")
    record = {"arm":arm,"training_seed":args.training_seed,"sample_order_sha256":captured["order"].hexdigest(),
              "samples":captured["n_samples"],"status": "complete", "training_hash": training_hash,
              "weights_sha256": digest_file(local / "model.safetensors"),
              "updates": captured["updates"], "age_projection_max_abs": maximum,
              "age_encoder_changed": changed, "initialization_check": captured.get("initialization"),
              "augmentation": captured["augmentation"],
              "loader": {**captured["counts"], **captured["rgb_counts"]},
              "specification": specification}
    atomic_text(local / "training_complete.json", json.dumps(record, indent=2) + "\n")
    stage = persistent / (arm + "_pretrained_model.tmp")
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(local, stage)
    if digest_file(stage / "model.safetensors") != record["weights_sha256"]:
        raise RuntimeError("C model copy to Drive failed verification.")
    stage.replace(destination)
    shutil.copy2(work / "training_metrics.jsonl", persistent / "training_metrics.jsonl")
    print(arm, "training complete and saved to Drive:", destination, flush=True)
    print("No optimizer checkpoints were copied; the completed final model will be reused.", flush=True)


if __name__ == "__main__":
    main()
