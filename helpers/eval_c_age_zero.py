#!/usr/bin/env python3
"""Keep the trained C policy fixed and replace both camera-age inputs with zero."""

import argparse
import json
from pathlib import Path


def run_zero_evaluation(evaluate, policy_class, zero_like):
    delivered = []
    original = policy_class.set_camera_ages

    def set_zero(policy, ages):
        zeros = zero_like(ages)
        delivered.append(zeros.detach().cpu().reshape(-1).tolist())
        original(policy, zeros)

    policy_class.set_camera_ages = set_zero
    try:
        evaluate()
    finally:
        policy_class.set_camera_ages = original
    return delivered


def record_delivered_ages(root, delivered):
    root = Path(root)
    original = root / 'age_input_trace.jsonl'
    truth = [json.loads(line) for line in original.read_text().splitlines()]
    if len(truth) != len(delivered):
        raise RuntimeError('Missing zero-age input records.')
    (root / 'camera_age_truth.jsonl').write_bytes(original.read_bytes())
    rows = []
    for camera, ages in zip(truth, delivered, strict=True):
        if ages != [0, 0]:
            raise RuntimeError('The policy received a nonzero age during the zero-age ablation.')
        row = dict(camera)
        row['true_history_image_ages'] = row['history_image_ages']
        row['history_image_ages'] = ages
        rows.append(row)
    original.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    metadata = json.loads((root / 'age_conditioning.json').read_text())
    metadata.update(age_mode='zero', age_inputs_match_trace=False,
        camera_truth_matches_trace=True, delivered_age_inputs_all_zero=True,
        scope='Both history slots at every control step, including before the outage.',
        source='Same trained C checkpoint, RGB and state; override only the delivered age tensor.')
    (root / 'age_conditioning.json').write_text(json.dumps(metadata, indent=2) + '\n')


def main():
    import torch
    import eval_c
    from age_policy import AgeDiffusionPolicy

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--output_dir', required=True)
    args, _ = parser.parse_known_args()
    delivered = run_zero_evaluation(eval_c.main, AgeDiffusionPolicy, torch.zeros_like)
    record_delivered_ages(args.output_dir, delivered)


if __name__ == '__main__':
    main()
