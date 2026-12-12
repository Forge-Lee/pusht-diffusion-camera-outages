"""Use B's exact RGB remapping and attach acquisition-based history ages."""

import bisect
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent / "support"))
import train_pusht_burst as burst
from age_policy import AGE_KEY


class AgeDataset(Dataset):
    def __init__(self, dataset, spans, sources, counts):
        self.dataset = dataset
        self.spans = spans
        self.ends = [hi for _, hi in spans]
        self.sources = sources
        self.counts = counts
        for key in ("meta", "num_frames", "num_episodes", "episode_data_index", "repo_id"):
            setattr(self, key, getattr(dataset, key))

    def __len__(self):
        return len(self.dataset)

    def ages_for_index(self, index):
        episode = bisect.bisect_right(self.ends, index)
        lo, hi = self.spans[episode]
        queries = [max(lo, index - 1), index]
        return [[float(index - self.sources[query])] for query in queries]

    def __getitem__(self, index):
        index = int(index)
        item = self.dataset[index]
        ages = self.ages_for_index(index)
        self.counts["age_slots"] += len(ages)
        self.counts["positive_age_slots"] += sum(age[0] > 0 for age in ages)
        self.counts["max_history_age"] = max(self.counts["max_history_age"], *(age[0] for age in ages))
        return {**item, AGE_KEY: torch.tensor(ages, dtype=torch.float32)}


def make_augmented_dataset(dataset, recorded_b_plan=None):
    if (dataset.repo_id != "lerobot/pusht" or dataset.episodes is not None
            or dataset.image_transforms is not None
            or list(dataset.meta.video_keys) != [burst.IMAGE]
            or dataset.delta_indices.get(burst.IMAGE) != [-1, 0]):
        raise ValueError("C requires the same complete, single-camera Push-T dataset as B.")
    starts = dataset.episode_data_index["from"].tolist()
    ends = dataset.episode_data_index["to"].tolist()
    spans = list(zip(starts, ends, strict=True))
    sources, plan = burst.make_schedule(spans, len(dataset))
    if recorded_b_plan is not None and recorded_b_plan["episodes"] != plan:
        raise ValueError("C's per-demonstration masks differ from the recorded B training masks.")
    counts = {"windows": 0, "rgb_slots": 0, "held_rgb_slots": 0,
              "age_slots": 0, "positive_age_slots": 0, "max_history_age": 0}
    # The native B audit also attaches its proven RGB-only timestamp remapping.
    rgb_counts = {"windows": 0, "rgb_slots": 0, "held_rgb_slots": 0}
    audit = burst.audit_and_attach(dataset, spans, sources, plan, rgb_counts)
    wrapper = AgeDataset(dataset, spans, sources, counts)
    lo, _ = spans[audit["episode"]]
    first = lo + audit["first_missing"]
    recovery = lo + audit["first_fresh"]
    expected = {first: [[1.0], [1.0]], recovery - 1: [[10.0], [10.0]],
                recovery: [[11.0], [0.0]]}
    for index, ages in expected.items():
        if wrapper.ages_for_index(index) != ages:
            raise RuntimeError("Age history and held RGB sources are not aligned.")
    return wrapper, {"audit": audit, "episodes": plan,
                     "scheduled_missing_frames": sum(a != b for a, b in enumerate(sources)),
                     "b_saved_schedule_verified": recorded_b_plan is not None,
                     "age_definition": "decision index minus RGB source index"}, counts, rgb_counts
