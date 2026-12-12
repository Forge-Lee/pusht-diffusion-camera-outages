"""CPU-only interface checks: python -m unittest -v test_frame_loss.py"""
import random
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from collections import deque
from eval_frame_loss import apply_frame, make_mask, main


def runs(mask):
    lengths = []
    count = 0
    for dropped in mask + [False]:
        if dropped:
            count += 1
        elif count:
            lengths.append(count)
            count = 0
    return lengths


class Image:
    def __init__(self, values):
        self.values = list(values)

    def clone(self):
        return Image(self.values)


class FrameLossTests(unittest.TestCase):
    def test_clean_is_all_fresh(self):
        self.assertFalse(any(make_mask('clean', 300, 16, 60, 10, 42)))

    def test_matched_budget_and_exact_burst_lengths(self):
        for seed in range(100):
            random_mask = make_mask('random', 300, 16, 60, 10, seed)
            self.assertEqual(sum(random_mask), 60)
            self.assertFalse(any(random_mask[:16]))
            for length in [5, 10, 20]:
                mask = make_mask('burst', 300, 16, 60, length, seed)
                self.assertEqual(sum(mask), 60)
                self.assertFalse(any(mask[:16]))
                self.assertEqual(runs(mask), [length] * (60 // length))

    def test_rng_is_repeatable_and_does_not_change_global_state(self):
        before = random.getstate()
        first = make_mask('burst', 300, 16, 60, 10, 42)
        self.assertEqual(before, random.getstate())
        self.assertEqual(first, make_mask('burst', 300, 16, 60, 10, 42))
        self.assertNotEqual(first, make_mask('burst', 300, 16, 60, 10, 43))

    def test_hold_last_valid_and_resume_without_input_mutation(self):
        first = Image([1, 2])
        delivered, held = apply_frame(first, None, False)
        self.assertIs(delivered, first)  # clean path preserves exact input
        first.values[0] = 99
        self.assertEqual(held.values, [1, 2])
        for current in [Image([3, 4]), Image([5, 6])]:
            delivered, held = apply_frame(current, held, True)
            self.assertEqual(delivered.values, [1, 2])
            self.assertNotEqual(current.values, delivered.values)
        fresh = Image([7, 8])
        delivered, held = apply_frame(fresh, held, False)
        self.assertIs(delivered, fresh)
        self.assertEqual(held.values, [7, 8])

    def test_early_termination_exposure_is_prefix_only(self):
        mask = make_mask('burst', 300, 16, 60, 10, 42)
        self.assertEqual(sum(mask[:16]), 0)
        self.assertEqual(sum(mask), 60)

    def test_invalid_requests_fail(self):
        for args in [('burst', 300, 16, 61, 10, 42),
                     ('burst', 20, 16, 4, 1, 42),
                     ('random', 300, 0, 60, 10, 42),
                     ('random', 300, 16, 285, 10, 42)]:
            with self.assertRaises(ValueError):
                make_mask(*args)

    def test_cli_rollout_integration_with_cpu_stubs(self):
        # Exercise the real CLI/wrapper, with small stubs standing in for the GPU
        # and legacy evaluator. Verify current state survives RGB replacement.
        import numpy as np

        class Tensor:
            def __init__(self, value):
                self.array = np.asarray(value)
                self.ndim, self.shape = self.array.ndim, self.array.shape

            def clone(self):
                return Tensor(self.array.copy())

            def cpu(self):
                return self

            def tolist(self):
                return self.array.tolist()

            def __getitem__(self, item):
                return Tensor(self.array[item])

            def any(self):
                return Tensor(self.array.any())

            def item(self):
                return self.array.item()

        class Policy:
            config = types.SimpleNamespace(n_obs_steps=2, image_features={'observation.image': 1})

            def select_action(self, batch):
                seen.append((batch['observation.image'].array.item(), batch['observation.state']))
                if not self._queues['action']:
                    self._queues['action'].extend([0, 0])
                return self._queues['action'].popleft()

        seen = []
        policy = Policy()
        env = types.SimpleNamespace(num_envs=1, call=lambda key: [8])
        original = types.ModuleType('lerobot.scripts.eval')

        def rollout(env, policy, seeds, return_observations, render_callback):
            policy._queues = {'action': deque()}
            for step in range(8):
                policy.select_action({'observation.image': Tensor([[[[step]]]]),
                                      'observation.state': step})
            return {'reward': Tensor([[0.1] * 8]), 'action': Tensor([[[0, 0]] * 8]),
                    'success': Tensor([[False] * 8])}

        rollout.__module__ = 'lerobot.scripts.eval'
        original.rollout = rollout
        original.init_logging = lambda: None
        original.eval = lambda: original.rollout(env, policy, seeds=[1000],
                                                 return_observations=False, render_callback=None)
        lerobot = types.ModuleType('lerobot')
        scripts = types.ModuleType('lerobot.scripts')
        lerobot.scripts, scripts.eval = scripts, original
        torch = types.ModuleType('torch')
        torch.manual_seed = lambda seed: None
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        modules = {'torch': torch, 'lerobot': lerobot, 'lerobot.scripts': scripts,
                   'lerobot.scripts.eval': original}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'result'
            args = ['eval_frame_loss.py', '--loss-mode=burst', '--missing-frames=4',
                    '--burst-length=2', '--warmup-steps=1', '--seed=1000',
                    '--eval.batch_size=1', f'--output_dir={output}']
            with patch.dict(sys.modules, modules), patch.object(sys, 'argv', args):
                main()
            plan = json.loads(next(output.glob('frame_loss/*.plan.json')).read_text())
            rows = [json.loads(s) for s in next(output.glob('frame_loss/*.trace.jsonl')).read_text().splitlines()]
            acquisition = 0
            for step, ((rgb, state), row) in enumerate(zip(seen, rows)):
                if not plan['mask'][step]:
                    acquisition = step
                self.assertEqual(rgb, acquisition)
                self.assertEqual(state, step)
                self.assertEqual(row['image_age'], step - acquisition)
                self.assertEqual(row['replanning'], step % 2 == 0)
            self.assertEqual(sum(r['dropped'] for r in rows), 4)
            self.assertIs(original.rollout, rollout)
            self.assertNotIn('select_action', policy.__dict__)


if __name__ == '__main__':
    unittest.main()
