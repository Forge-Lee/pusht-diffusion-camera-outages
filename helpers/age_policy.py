"""Age-conditioned Diffusion Policy for the pinned legacy LeRobot checkout."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_model

from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionModel, DiffusionPolicy
from lerobot.common.policies.normalize import Normalize, Unnormalize
from lerobot.common.policies.pretrained import PreTrainedPolicy
from lerobot.common.policies.utils import populate_queues
from lerobot.configs.policies import PreTrainedConfig


AGE_KEY = "observation.image_age"
AGE_CONFIG = {
    "format": "pusht_age_conditioning_v1",
    "age_units": "control_steps",
    "age_reference": "current_decision_step_minus_image_acquisition_step",
    "history_order": "oldest_to_latest",
    "history_steps": 2,
    "transform": "log1p_without_clipping",
    "embedding_dim_per_slot": 8,
    "mlp_hidden_dim": 16,
    "projection": "additional_zero_initialized_FiLM_input_weights",
}


class AgeConditionLinear(nn.Module):
    """Keep the original projection and add an initially zero age projection."""

    def __init__(self, original, age_features):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.weight = original.weight
        self.bias = original.bias
        self.age_weight = nn.Parameter(original.weight.new_zeros(self.out_features, age_features))

    def forward(self, condition):
        original = F.linear(condition[..., :self.in_features], self.weight, self.bias)
        age = F.linear(condition[..., self.in_features:], self.age_weight)
        return original + age


class AgeDiffusionModel(DiffusionModel):
    def __init__(self, config):
        super().__init__(config)
        # Preserve the RNG stream used by the original model and training sampler.
        with torch.random.fork_rng(devices=[]):
            self.age_encoder = nn.Sequential(nn.Linear(1, 16), nn.Mish(), nn.Linear(16, 8))
        for module in list(self.unet.modules()):
            if hasattr(module, "cond_encoder"):
                original = module.cond_encoder[1]
                if not isinstance(original, nn.Linear):
                    raise TypeError("Unexpected FiLM layer in this LeRobot checkout.")
                module.cond_encoder[1] = AgeConditionLinear(original, 8 * config.n_obs_steps)

    def _prepare_global_conditioning(self, batch):
        original = super()._prepare_global_conditioning(batch)
        ages = batch[AGE_KEY]
        expected = (original.shape[0], self.config.n_obs_steps, 1)
        if tuple(ages.shape) != expected:
            raise ValueError(f"Expected age tensor {expected}; received {tuple(ages.shape)}.")
        embedding = self.age_encoder(torch.log1p(ages.to(dtype=original.dtype)))
        return torch.cat([original, embedding.flatten(start_dim=1)], dim=-1)


class AgeDiffusionPolicy(DiffusionPolicy):
    config_class = DiffusionPolicy.config_class
    name = "diffusion_age"

    def __init__(self, config, dataset_stats=None):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        if config.n_obs_steps != 2:
            raise ValueError("This C experiment uses the original two observation slots.")
        self.normalize_inputs = Normalize(config.input_features, config.normalization_mapping, dataset_stats)
        self.normalize_targets = Normalize(config.output_features, config.normalization_mapping, dataset_stats)
        self.unnormalize_outputs = Unnormalize(config.output_features, config.normalization_mapping, dataset_stats)
        self.diffusion = AgeDiffusionModel(config)
        self.reset()

    def reset(self):
        super().reset()
        self._camera_age_history = None

    def set_camera_ages(self, ages):
        self._camera_age_history = ages

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, *, config=None, dataset_stats=None,
                        map_location="cpu", **kwargs):
        path = Path(pretrained_name_or_path)
        if not path.is_dir():
            raise FileNotFoundError("Use the exported local checkpoint; no model download is needed.")
        config = config or PreTrainedConfig.from_pretrained(path)
        sidecar = path / "age_config.json"
        is_c_checkpoint = sidecar.is_file()
        if is_c_checkpoint and json.loads(sidecar.read_text()) != AGE_CONFIG:
            raise ValueError("The C checkpoint uses a different age definition or architecture.")
        policy = cls(config, dataset_stats=dataset_stats)
        missing, unexpected = load_model(policy, str(path / "model.safetensors"), strict=False)
        age_keys = {name for name in policy.state_dict()
                    if ".age_encoder." in name or name.endswith(".age_weight")}
        expected_missing = set() if is_c_checkpoint else age_keys
        if set(missing) != expected_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing}; unexpected={unexpected}.")
        policy.to(map_location)
        policy.eval()
        return policy

    def _save_pretrained(self, save_directory):
        super()._save_pretrained(save_directory)
        directory = Path(save_directory)
        config_path = directory / "config.json"
        config = json.loads(config_path.read_text())
        config["type"] = "diffusion"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        (directory / "age_config.json").write_text(json.dumps(AGE_CONFIG, indent=2) + "\n")

    @torch.no_grad()
    def select_action(self, batch):
        if self._camera_age_history is None:
            raise RuntimeError("The camera wrapper must provide acquisition-based history ages.")
        batch = self.normalize_inputs(batch)
        if self.config.image_features:
            batch["observation.images"] = torch.stack(
                [batch[key] for key in self.config.image_features], dim=-4)
        self._queues = populate_queues(self._queues, batch)
        if not self._queues["action"]:
            history = {key: torch.stack(list(self._queues[key]), dim=1)
                       for key in batch if key in self._queues}
            history[AGE_KEY] = self._camera_age_history
            actions = self.diffusion.generate_actions(history)
            actions = self.unnormalize_outputs({"action": actions})["action"]
            self._queues["action"].extend(actions.transpose(0, 1))
        return self._queues["action"].popleft()


def install_policy_class():
    """Install C in this process without changing the transferred LeRobot source."""
    from lerobot.common.policies import factory
    original = factory.get_policy_class

    def get_policy_class(name):
        return AgeDiffusionPolicy if name == "diffusion" else original(name)

    factory.get_policy_class = get_policy_class
    return original
