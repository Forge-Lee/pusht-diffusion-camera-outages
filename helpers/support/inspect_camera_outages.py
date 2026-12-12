#!/usr/bin/env python3
"""CPU-only content inspection of camera_inputs.npz from verify_camera_input.py.

Run: python inspect_camera_outages.py --audit-dir outputs/eval/camera_audit_1000
Requires NumPy and Pillow already used in the evaluation environment; no torch.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def blue_point_mask(frame):
    """Approximate saturated-blue agent marker, NOT a semantic segmentation model."""
    red, green, blue = frame
    mask = (blue - red > 0.20) & (blue - green > 0.10) & (blue > 0.60)
    # Include a small border around the marker to cover antialiased edge pixels.
    padded = np.pad(mask, 2)
    return np.logical_or.reduce([
        padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
        for dy in range(5) for dx in range(5)
    ])


def difference_metrics(anchor, current):
    diff = np.abs(current - anchor)
    changed = np.max(diff, axis=0) > (2 / 255)
    keep = ~(blue_point_mask(anchor) | blue_point_mask(current))
    if not keep.any():
        raise ValueError('Blue-point mask unexpectedly covers the full image.')
    return {
        'rgb_mae': float(diff.mean()),
        'changed_pct': float(changed.mean() * 100),
        'outside_blue_mae': float(diff[:, keep].mean()),
        'outside_blue_changed_pct': float(changed[keep].mean() * 100),
    }


def find_outages(dropped):
    events = []
    step = 0
    while step < len(dropped):
        if not dropped[step]:
            step += 1
            continue
        start = step
        while step + 1 < len(dropped) and dropped[step + 1]:
            step += 1
        events.append((start, step))
        step += 1
    return events


def save_sheet(raw, policy, ages, trace, indices, destination, title):
    tile, label_height, header = 192, 32, 65
    canvas = Image.new('RGB', (tile * 3, header + len(indices) * (tile + label_height)), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 8), title, fill='black')
    for col, text in enumerate(['Current RGB', 'Actual policy RGB', 'Difference (x4)']):
        draw.text((col * tile + 5, 39), text, fill='black')
    for row_index, step in enumerate(indices):
        a = np.moveaxis(raw[step], 0, -1)
        b = np.moveaxis(policy[step], 0, -1)
        y = header + row_index * (tile + label_height)
        replan = int(trace[step]['replanning'])
        label = f't={step} age={int(ages[step])} replan={replan}'
        for col, frame in enumerate([a, b, np.abs(a - b) * 4]):
            draw.text((col * tile + 4, y + 6), label, fill='black')
            pixels = np.rint(np.clip(frame, 0, 1) * 255).astype(np.uint8)
            panel = Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST)
            canvas.paste(panel, (col * tile, y + label_height))
    canvas.save(destination)


def inspect(root):
    with np.load(root / 'camera_inputs.npz', allow_pickle=False) as data:
        raw = data['raw_rgb'].copy()
        policy = data['policy_rgb'].copy()
        dropped = data['dropped'].astype(bool)
        ages = data['image_age'].copy()
    if raw.ndim != 5 or raw.shape[1:3] != (1, 3) or raw.shape != policy.shape:
        raise ValueError(f'Expected (T,1,3,H,W) RGB arrays; got {raw.shape}, {policy.shape}')
    raw, policy = raw[:, 0], policy[:, 0]
    traces = list((root / 'frame_loss').glob('*.trace.jsonl'))
    if len(traces) != 1:
        raise ValueError('Expected one episode trace in each audit directory.')
    trace = [json.loads(s) for s in traces[0].read_text().splitlines()]
    if not len(raw) == len(policy) == len(dropped) == len(ages) == len(trace):
        raise ValueError('Image arrays and trace lengths differ.')
    for step, row in enumerate(trace):
        if bool(row['dropped']) != bool(dropped[step]) or row['image_age'] != int(ages[step]):
            raise ValueError('Image metadata differs from the episode trace.')
    output = root / 'outage_analysis'
    output.mkdir(exist_ok=True)
    reports = []
    print(f'\n{root}')
    print('outage | observed steps | recovery | stale replans | peak RGB change | peak change outside blue')
    for number, (start, end) in enumerate(find_outages(dropped), 1):
        if start == 0:
            raise ValueError('No fresh frame available before outage.')
        before = start - 1
        recovery = end + 1 if end + 1 < len(raw) else None
        # Include EVERY missing frame: endpoint similarity alone misses move-and-return.
        values = [difference_metrics(raw[before], raw[t]) for t in range(start, end + 1)]
        replan_steps = [t for t in range(start, end + 1) if trace[t]['replanning']]
        pixel_ok = all(np.array_equal(policy[t], raw[before]) for t in range(start, end + 1))
        row = {
            'outage': number, 'start': start, 'last_missing_step': end,
            'observed_length': end - start + 1, 'recovery_step': recovery,
            'replans_with_latest_rgb_frozen': len(replan_steps),
            'max_latest_rgb_age_at_those_replans': max((int(ages[t]) for t in replan_steps), default=0),
            'peak_changed_pct_during_outage': max(v['changed_pct'] for v in values),
            'peak_outside_blue_changed_pct_during_outage': max(v['outside_blue_changed_pct'] for v in values),
            'peak_outside_blue_mae_during_outage': max(v['outside_blue_mae'] for v in values),
            'policy_pixels_equal_last_fresh': pixel_ok,
        }
        if recovery is not None:
            row['before_to_recovery_changed_pct'] = difference_metrics(raw[before], raw[recovery])['changed_pct']
        reports.append(row)
        indices = sorted(set([before, start, (start + end) // 2, end] +
                             ([recovery] if recovery is not None else [])))
        save_sheet(raw, policy, ages, trace, indices,
                   output / f'outage_{number:02d}_steps_{start}_{end}.png',
                   f'Outage {number}: t={start}..{end}; observed length={end-start+1}')
        recovery_text = str(recovery) if recovery is not None else 'episode ended'
        print(f"{number:6d} | {start:3d}..{end:<3d} ({end-start+1:2d}) | {recovery_text:13s} | "
              f"{len(replan_steps):13d} | {row['peak_changed_pct_during_outage']:14.3f}% | "
              f"{row['peak_outside_blue_changed_pct_during_outage']:22.3f}%")
    report = {
        'audit_dir': str(root), 'episodes': 1, 'outages': reports,
        'notes': [
            'Differences compare each current raw frame with the last fresh raw frame before that outage.',
            'Changed pixel threshold is max-channel difference > 2/255 on RGB in [0,1].',
            'Outside-blue numbers use a heuristic blue-marker mask, not verified T-object segmentation.',
            'Low full-image error does not establish task irrelevance; background occupies most pixels.',
            'Contact sheets show selected steps; peak metrics include every observed missing step.',
            'These selected episodes describe cases; they are not an unbiased estimate across all episodes.',
        ],
    }
    (output / 'outage_content.json').write_text(json.dumps(report, indent=2))
    if reports:
        keys = sorted(set().union(*(r.keys() for r in reports)))
        with (output / 'outage_content.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(reports)
    print('Saved:', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    for root in args.audit_dir:
        inspect(root)


if __name__ == '__main__':
    main()
