#!/usr/bin/env python3
"""Shared deterministic launcher for the original and camera-freeze evaluators.

Place alongside eval_frame_loss.py in the LeRobot repository root.
Run with PYTHONHASHSEED=0; other arguments are forwarded unchanged.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def configure(torch):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--entry', choices=['original', 'frame-loss'], required=True)
    options, rest = parser.parse_known_args()
    if os.environ.get('PYTHONHASHSEED') != '0':
        parser.error('Run `export PYTHONHASHSEED=0` before starting Python.')
    # Must be configured before importing torch / initializing CUDA.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    import lerobot.scripts.eval as original

    saved_make_policy = original.make_policy
    saved_eval_policy = original.eval_policy

    def make_policy(*args, **kwargs):
        # The legacy eval() re-enables benchmark / TF32. Apply our settings AFTER
        # those assignments, before policy construction and the first forward.
        configure(torch)
        return saved_make_policy(*args, **kwargs)

    def eval_policy(*args, **kwargs):
        configure(torch)
        print('[deterministic] benchmark=False; deterministic_algorithms=True; TF32=False', flush=True)
        return saved_eval_policy(*args, **kwargs)

    original.make_policy = make_policy
    original.eval_policy = eval_policy
    sys.argv = [sys.argv[0]] + rest
    try:
        if options.entry == 'original':
            original.init_logging()
            original.eval()
        else:
            from eval_frame_loss import main as frame_loss_main
            frame_loss_main()
    finally:
        original.make_policy = saved_make_policy
        original.eval_policy = saved_eval_policy
    output = None
    for index, argument in enumerate(rest):
        if argument.startswith('--output_dir='):
            output = argument.split('=', 1)[1]
        elif argument == '--output_dir' and index + 1 < len(rest):
            output = rest[index + 1]
    if output is not None:
        (Path(output) / 'determinism_config.json').write_text(json.dumps({
            'entry': options.entry, 'arguments': rest,
            'PYTHONHASHSEED': os.environ['PYTHONHASHSEED'],
            'CUBLAS_WORKSPACE_CONFIG': os.environ['CUBLAS_WORKSPACE_CONFIG'],
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'torch_version': torch.__version__,
        }, indent=2))


if __name__ == '__main__':
    main()
