#!/usr/bin/env python3
"""Replay one saved paired episode and inspect RGB at DiffusionPolicy.select_action.

Place alongside eval_frame_loss.py and run_deterministic.py in the LeRobot root.
No original source files or existing evaluation outputs are changed.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def read_json(path):
    return json.loads(Path(path).read_text())


def replace_cli(arguments, flag, value):
    result = []
    index = 0
    while index < len(arguments):
        arg = arguments[index]
        if arg == flag:
            index += 2
        elif arg.startswith(flag + '='):
            index += 1
        else:
            result.append(arg)
            index += 1
    return result + [f'{flag}={value}']


def check_pixels(raw, delivered, dropped, previous_valid, np):
    expected = previous_valid if dropped else raw
    if expected is None or not np.array_equal(delivered, expected):
        raise AssertionError('Actual policy RGB differs from the expected fresh / last-valid RGB.')
    return previous_valid if dropped else raw.copy()


def save_contact_sheet(raws, inputs, rows, destination, np):
    from PIL import Image, ImageDraw
    dropped = [r['dropped'] for r in rows]
    starts = [i for i, value in enumerate(dropped) if value and (i == 0 or not dropped[i-1])]
    indices = set()
    for start in starts[:2]:
        end = start
        while end + 1 < len(rows) and dropped[end + 1]:
            end += 1
        indices.update([max(0, start-1), start, min(start+1, end), end, min(end+1, len(rows)-1)])
    if not indices:
        indices.update(range(min(5, len(rows))))
    indices = sorted(indices)
    tile = 192
    row_height = tile + 28
    canvas = Image.new('RGB', (tile * 3, 30 + row_height * len(indices)), 'white')
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(['Current environment RGB', 'Actual policy input RGB', 'Difference (x4)']):
        draw.text((col * tile + 4, 8), label, fill='black')
    for n, index in enumerate(indices):
        raw = np.moveaxis(raws[index][0], 0, -1)
        seen = np.moveaxis(inputs[index][0], 0, -1)
        panels = [raw, seen, np.abs(raw - seen) * 4]
        row = rows[index]
        y = 30 + row_height * n
        label = f"t={index} age={row['image_age']} drop={int(row['dropped'])}"
        for col, panel in enumerate(panels):
            pixels = np.rint(np.clip(panel, 0, 1) * 255).astype('uint8')
            picture = Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST)
            draw.text((col * tile + 4, y + 4), label, fill='black')
            canvas.paste(picture, (col * tile, y + 25))
    canvas.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', type=Path, required=True)
    parser.add_argument('--env-seed', type=int, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '0':
        parser.error('First run: export PYTHONHASHSEED=0')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Use a new empty output directory.')
    reference = args.reference_dir
    config = read_json(reference / 'frame_loss_config.json')
    options = config['options']
    if options['rng_mode'] != 'paired':
        parser.error('Single-episode replay requires paired per-episode policy seeding.')
    deterministic = read_json(reference / 'determinism_config.json')
    if not deterministic['deterministic_algorithms']:
        parser.error('Reference must use the deterministic launcher.')
    matches = list((reference / 'frame_loss').glob(f'episode_*_seed_{args.env_seed}.trace.jsonl'))
    if len(matches) != 1:
        parser.error('Reference does not contain exactly one trace for the requested seed.')
    reference_rows = [json.loads(s) for s in matches[0].read_text().splitlines()]
    expected_episode = next(e for e in read_json(reference / 'eval_info.json')['per_episode']
                            if e['seed'] == args.env_seed)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import numpy as np
    import eval_frame_loss as frame_loss
    import run_deterministic as launcher
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy

    old_apply = frame_loss.apply_frame
    old_select = DiffusionPolicy.select_action
    pending = []
    raws, inputs, flags = [], [], []
    previous_valid = None
    image_key = options['image_key']

    def capture_raw(image, last_valid, dropped):
        if pending:
            raise RuntimeError('Unconsumed RGB capture; policy interface changed.')
        pending.append((image.detach().cpu().numpy().copy(), bool(dropped)))
        return old_apply(image, last_valid, dropped)

    def capture_policy(self, batch):
        nonlocal previous_valid
        if len(pending) != 1:
            raise RuntimeError('RGB capture missing at the actual policy entry.')
        raw, dropped = pending.pop()
        actual = batch[image_key].detach().cpu().numpy().copy()
        previous_valid = check_pixels(raw, actual, dropped, previous_valid, np)
        raws.append(raw)
        inputs.append(actual)
        flags.append(dropped)
        return old_select(self, batch)

    arguments = list(config['lerobot_arguments'])
    for flag, value in [('--seed', args.env_seed), ('--eval.n_episodes', 1),
                        ('--output_dir', args.output_dir)]:
        arguments = replace_cli(arguments, flag, value)
    custom = [f"--{key.replace('_', '-')}={value}" for key, value in options.items()]
    saved_argv = sys.argv
    frame_loss.apply_frame = capture_raw
    DiffusionPolicy.select_action = capture_policy
    try:
        sys.argv = [sys.argv[0], '--entry=frame-loss'] + custom + arguments
        launcher.main()
    finally:
        sys.argv = saved_argv
        frame_loss.apply_frame = old_apply
        DiffusionPolicy.select_action = old_select

    output = args.output_dir
    trace = next((output / 'frame_loss').glob('*.trace.jsonl'))
    rows = [json.loads(s) for s in trace.read_text().splitlines()]
    actual_episode = read_json(output / 'eval_info.json')['per_episode'][0]
    pixels_ok = len(raws) == len(rows) and flags == [r['dropped'] for r in rows]
    replay_ok = len(rows) == len(reference_rows) and all(
        r['action'] == old['action'] and r['reward'] == old['reward']
        and r['dropped'] == old['dropped'] and r['image_age'] == old['image_age']
        for r, old in zip(rows, reference_rows)
    ) and all(actual_episode[k] == expected_episode[k]
              for k in ['seed', 'sum_reward', 'max_reward', 'success'])
    changed_drops = sum(bool(np.any(raw != actual))
                        for raw, actual, drop in zip(raws, inputs, flags) if drop)
    np.savez_compressed(output / 'camera_inputs.npz',
                        raw_rgb=np.stack(raws), policy_rgb=np.stack(inputs),
                        dropped=np.asarray(flags),
                        image_age=np.asarray([r['image_age'] for r in rows]))
    save_contact_sheet(raws, inputs, rows, output / 'camera_comparison.png', np)
    report = {
        'env_seed': args.env_seed,
        'frames_captured': len(rows), 'dropped_frames': sum(flags),
        'frozen_frames_differing_from_current_rgb': changed_drops,
        'pixel_checks_passed': pixels_ok,
        'reference_actions_rewards_and_result_exactly_match': replay_ok,
        'capture_point': 'DiffusionPolicy.select_action before normalization / visual encoding',
        'reference_dir': str(reference),
    }
    (output / 'camera_audit.json').write_text(json.dumps(report, indent=2))
    print('\nCAMERA AUDIT\n' + json.dumps(report, indent=2))
    print('Comparison image:', output / 'camera_comparison.png')
    if not pixels_ok or not replay_ok:
        raise SystemExit('Audit did not fully pass; inspect report before further comparisons.')


if __name__ == '__main__':
    main()
