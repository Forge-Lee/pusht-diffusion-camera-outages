#!/usr/bin/env python3
"""Run the unchanged fixed-outage evaluator while providing C's camera ages."""

from collections import deque
import json
from pathlib import Path
import sys


def main():
    helpers = Path(__file__).resolve().parent
    sys.path.insert(0, str(helpers / "support"))
    import torch
    import eval_frame_loss
    import run_fixed_outage
    import lerobot.scripts.eval as native
    from lerobot.common.policies import factory
    from age_policy import AGE_CONFIG, install_policy_class

    policy_path = eval_frame_loss.cli_value(sys.argv[1:], "--policy.path")
    output = eval_frame_loss.cli_value(sys.argv[1:], "--output_dir")
    if policy_path is None or not (Path(policy_path) / "age_config.json").is_file():
        raise ValueError("C evaluation requires the completed age-conditioned checkpoint.")
    if output is None:
        raise ValueError("Pass a new output directory.")
    state = {"policy": None, "acquisition": None, "history": deque(maxlen=2), "rows": []}
    original_make, original_apply = native.make_policy, eval_frame_loss.apply_frame
    original_class = install_policy_class()

    def make_policy(*args, **kwargs):
        policy = original_make(*args, **kwargs)
        state["policy"] = policy
        return policy

    def apply_frame(image, last_valid, dropped):
        delivered, last_valid = original_apply(image, last_valid, dropped)
        step = len(state["rows"])
        if not dropped:
            state["acquisition"] = step
        if state["acquisition"] is None:
            raise RuntimeError("A valid image is required before the first camera outage.")
        history = state["history"]
        if not history:
            history.extend([state["acquisition"]] * 2)
        else:
            history.append(state["acquisition"])
        ages = [step - acquisition for acquisition in history]
        policy = state["policy"]
        policy.set_camera_ages(torch.tensor([[ [float(age)] for age in ages ]],
                                          dtype=torch.float32, device=image.device))
        state["rows"].append({"step": step, "dropped": bool(dropped),
                              "history_image_ages": ages,
                              "replanning": not bool(policy._queues["action"])})
        return delivered, last_valid

    native.make_policy = make_policy
    eval_frame_loss.apply_frame = apply_frame
    try:
        run_fixed_outage.main()
    finally:
        native.make_policy = original_make
        eval_frame_loss.apply_frame = original_apply
        factory.get_policy_class = original_class
    root = Path(output)
    traces = list((root / "frame_loss").glob("*.trace.jsonl"))
    if len(traces) != 1:
        raise RuntimeError("Expected one episode in each resumable C evaluation.")
    reference = [json.loads(line) for line in traces[0].read_text().splitlines()]
    if len(reference) != len(state["rows"]):
        raise RuntimeError("The C age input log and evaluator trace have different lengths.")
    for actual, expected in zip(state["rows"], reference, strict=True):
        if any(actual[key] != expected[key] for key in actual):
            raise RuntimeError(f"C received mismatched image ages at step {actual['step']}.")
    (root / "age_input_trace.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in state["rows"]))
    (root / "age_conditioning.json").write_text(json.dumps({
        "configuration": AGE_CONFIG, "age_inputs_match_trace": True,
        "source": "actual camera freshness flags; no object pose or future observations",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
