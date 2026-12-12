#!/usr/bin/env python3
"""Run 50 zero-age outage episodes; reuse the completed correct-age C comparison."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import run_colab_experiments as control
from run_c_experiments import audit_c, cache_checkpoint


def audit_zero(read, seed):
    stats, trace = control.audit_result(read, 'C_age_zero', 'fixed60', seed)
    info = json.loads(read('age_conditioning.json'))
    if (info.get('age_mode') != 'zero' or not info.get('delivered_age_inputs_all_zero')
            or not info.get('camera_truth_matches_trace') or info.get('age_inputs_match_trace') is not False):
        raise ValueError('Expected an explicit zero-age ablation record.')
    actual = [json.loads(line) for line in read('age_input_trace.jsonl').splitlines()]
    truth = [json.loads(line) for line in read('camera_age_truth.jsonl').splitlines()]
    if len(actual) != len(trace) or len(truth) != len(trace):
        raise ValueError('Incomplete age-input audit log.')
    for step, (row, camera, reference) in enumerate(zip(actual, truth, trace, strict=True)):
        expected = [step - (15 if 16 <= step <= 75 else step),
                    step - (15 if 16 <= step <= 75 else step)]
        previous = (15 if 16 <= step - 1 <= 75 else max(0, step - 1))
        expected[0] = step - previous
        if (row['step'] != step or row['history_image_ages'] != [0, 0]
                or row['true_history_image_ages'] != expected
                or reference['history_image_ages'] != expected
                or camera['history_image_ages'] != expected
                or row['dropped'] != reference['dropped']
                or row['replanning'] != reference['replanning']):
            raise ValueError(f'Zero-age inputs or camera truth disagree at step {step}.')
    return stats, trace


def check_initial_actions(reference, ablated):
    # At step zero both age inputs are [0, 0]; the first action queue must agree.
    # The next replan at step eight can already differ under the all-zero input.
    for before, after in zip(reference[:8], ablated[:8], strict=True):
        if before['action'] != after['action']:
            raise RuntimeError('First action queue differs before the age inputs differ; inspect seeds and weights.')


def write_summary(reference, current, directory, seeds, source_hash, runtime):
    table, raw = [], []
    for name, records in [('C_true_age', reference), ('C_age_zero', current)]:
        values = [records[seed][0] for seed in seeds if seed in records]
        if not values:
            continue
        table.append({'run': name, 'episodes': len(values),
            'successes': sum(row['success'] for row in values),
            'success_percent': 100 * sum(row['success'] for row in values) / len(values),
            'mean_max_reward': sum(row['max_reward'] for row in values) / len(values),
            'mean_missing_frames': sum(row['actual_missing_frames'] for row in values) / len(values),
            'full_missing': sum(row['actual_missing_frames'] == 60 for row in values),
            'partial_missing': sum(0 < row['actual_missing_frames'] < 60 for row in values),
            'zero_missing': sum(row['actual_missing_frames'] == 0 for row in values),
            'evaluation_gpu': runtime['gpu']})
        raw.extend({**row, 'run': name, 'evaluation_gpu': runtime['gpu']} for row in values)
    # Positive values mean that correct age outperformed all-zero age.
    delta = control.paired_delta({s: value[0] for s, value in current.items()},
                                 {s: value[0] for s, value in reference.items()})
    report = {'status': 'complete' if len(current) == len(seeds) else 'partial',
        'protocol': control.PROTOCOL, 'age_mode': 'zero', 'source_experiment_hash': source_hash,
        'requested_seeds': seeds, 'new_completed_episodes': len(current), 'new_expected_episodes': len(seeds),
        'reused_correct_age_episodes': len(reference), 'training_runs': 0, 'ab_rollouts_rerun': 0,
        'table': table, 'true_age_minus_zero_age': delta,
        'interpretation': 'Inference-time diagnostic on the same C weights, not a matched retraining ablation. '
            'Both age slots are zero at every step; this also changes normal [1, 0] history ages.'}
    control.atomic_text(directory / 'summary.json', json.dumps(report, indent=2) + '\n')
    for filename, rows in [('condition_summary.csv', table), ('per_episode.csv', raw)]:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        control.atomic_text(directory / filename, buffer.getvalue())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--helpers', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--model-cache', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--first-seed', type=int, default=2000)
    args = parser.parse_args()
    source, output, work = args.source.resolve(), args.output.resolve(), args.work.resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Use a separate output directory; preserve the original C results.')
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    if not seeds:
        raise ValueError('At least one episode is required.')
    source_experiment = json.loads((source / 'evaluation/experiment.json').read_text())
    specification = source_experiment['specification']
    summary = json.loads((source / 'evaluation/summary.json').read_text())
    if control.digest_object(specification) != source_experiment['experiment_hash'] or summary['status'] != 'complete':
        raise ValueError('A complete verified C experiment is required.')
    if not set(seeds).issubset(specification['environment_seeds']):
        raise ValueError('A requested seed is missing from the original C experiment.')
    runtime = control.runtime_info('cuda')
    if {k: v for k, v in runtime.items() if k != 'python_full'} != specification['runtime']:
        raise ValueError('Use the same T4 GPU and core software as the completed C run.')
    for name, checksum in specification['code'].items():
        if control.digest_file(args.helpers / name) != checksum:
            raise ValueError(f'The C helper differs from the completed experiment: {name}')
    ab_manifest = json.loads((args.assets / 'assets_manifest.json').read_text())
    ab_reference = json.loads((source / 'evaluation/ab_reference_experiment.json').read_text())
    if ab_manifest['files'] != ab_reference['specification']['source_files']:
        raise ValueError('The transferred native source changed.')
    for name in ('run_fixed_outage.py', 'support/eval_frame_loss.py', 'support/run_deterministic.py'):
        if control.digest_file(args.helpers / name) != ab_reference['specification']['helper_hashes'][name]:
            raise ValueError(f'The camera-outage evaluator changed: {name}')
    checkpoint = source / 'C_pretrained_model'
    training = json.loads((checkpoint / 'training_complete.json').read_text())
    if training['status'] != 'complete' or training['weights_sha256'] != specification['weights_sha256']:
        raise ValueError('C training record differs from the completed evaluation.')
    for name, field in [('config.json', 'effective_config_sha256'), ('age_config.json', 'age_config_sha256')]:
        if control.digest_file(checkpoint / name) != specification[field]:
            raise ValueError(f'C checkpoint configuration changed: {name}')
    if control.digest_file(checkpoint / 'model.safetensors') != specification['weights_sha256']:
        raise ValueError('C weights differ from the completed evaluation.')
    reference = {}
    print('Verifying the existing C checkpoint and correct-age references; no rollout is being repeated.', flush=True)
    for seed in seeds:
        path = source / f'evaluation/episodes/C_fixed60/seed_{seed}.zip'
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f'Corrupt correct-age reference for seed {seed}; the original file is left untouched.')
            completed = json.loads(archive.read('completed.json'))
            reference[seed] = audit_c(archive.read, 'fixed60', seed)
            if (completed['experiment_hash'] != source_experiment['experiment_hash']
                    or completed['stats'] != reference[seed][0]):
                raise ValueError(f'Invalid correct-age reference for seed {seed}; no reference rerun is scheduled.')

    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    tools = Path(__file__).resolve().parent
    fingerprint = {'protocol': control.PROTOCOL, 'age_mode': 'zero',
        'source_experiment_hash': source_experiment['experiment_hash'], 'seeds': seeds,
        'weights_sha256': specification['weights_sha256'], 'runtime': specification['runtime'],
        'helpers': {name: control.digest_file(tools / name) for name in ('eval_c_age_zero.py', 'run_age_zero.py')}}
    experiment_hash = control.digest_object(fingerprint)
    metadata = output / 'experiment.json'
    if metadata.is_file() and json.loads(metadata.read_text())['experiment_hash'] != experiment_hash:
        raise ValueError('Ablation settings changed; choose a new output directory.')
    control.atomic_text(metadata, json.dumps({'experiment_hash': experiment_hash, 'specification': fingerprint}, indent=2)+'\n')
    control.atomic_text(output / 'runtime_details.json', json.dumps(runtime, indent=2)+'\n')
    control.atomic_text(output / 'source_C_experiment.json', json.dumps(source_experiment, indent=2)+'\n')
    local_checkpoint = cache_checkpoint(checkpoint, args.model_cache.resolve())
    repo = args.assets.resolve() / 'lerobot_repo'
    env = {**os.environ, 'PYTHONHASHSEED': '0', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
        'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'HF_HUB_OFFLINE': '1',
        'SDL_VIDEODRIVER': 'dummy', 'SDL_AUDIODRIVER': 'dummy', 'WANDB_MODE': 'disabled',
        'PYTHONPATH': str(repo) + os.pathsep + str(args.helpers.resolve()) + os.pathsep + str(tools)}
    current = {}
    write_summary(reference, current, output, seeds, source_experiment['experiment_hash'], runtime)
    print(f'Reusing {len(reference)} correct-age C episodes; no training and no A/B rollouts.', flush=True)
    for index, seed in enumerate(seeds, 1):
        destination = output / f'episodes/C_age_zero/seed_{seed}.zip'
        previous = control.load_archive(destination, experiment_hash, 'C_age_zero', 'fixed60', seed)
        if previous is not None:
            with ZipFile(destination) as archive:
                previous = audit_zero(archive.read, seed)
            print(f'[{index}/{len(seeds)}] resume C_age_zero, seed {seed}', flush=True)
        else:
            directory = work / f'episodes/seed_{seed}'
            if directory.exists():
                shutil.rmtree(directory)
            command = [sys.executable, str(tools / 'eval_c_age_zero.py'),
                '--condition=fixed', '--outage-start=16', '--outage-length=60',
                '--policy.path=' + str(local_checkpoint), '--env.type=pusht', '--env.episode_length=300',
                '--eval.n_episodes=1', '--eval.batch_size=1', '--eval.use_async_envs=false',
                '--device=cuda', '--use_amp=false', f'--seed={seed}', '--output_dir=' + str(directory)]
            log = work / f'logs/seed_{seed}.log'
            print(f'[{index}/{len(seeds)}] C_age_zero, seed {seed}', flush=True)
            try:
                control.execute(command, repo, log, env, f'C_age_zero, seed {seed}')
                previous = audit_zero(lambda name: (directory / name).read_bytes(), seed)
                check_initial_actions(reference[seed][1], previous[1])
                shutil.copy2(log, directory / 'console.log')
                control.save_archive(directory, destination, {'experiment_hash': experiment_hash, 'stats': previous[0]})
            except BaseException:
                if log.exists():
                    control.atomic_text(output / f'failure_logs/seed_{seed}.log', log.read_text(errors='replace'))
                raise
            shutil.rmtree(directory)
        check_initial_actions(reference[seed][1], previous[1])
        current[seed] = previous
        report = write_summary(reference, current, output, seeds, source_experiment['experiment_hash'], runtime)
        stats = previous[0]
        print(f"  success={stats['success']}, max_reward={stats['max_reward']:.4f}, "
              f"steps={stats['steps']}, drops={stats['actual_missing_frames']}; saved to Drive.", flush=True)

    # Include the original reference trajectories without rerunning or rewriting them.
    result_zip = output / 'results.zip'
    temporary = output / 'results.zip.tmp'
    with ZipFile(temporary, 'w', ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path not in (result_zip, temporary) and not path.name.endswith('.tmp'):
                archive.write(path, path.relative_to(output))
        for seed in seeds:
            archive.write(source / f'evaluation/episodes/C_fixed60/seed_{seed}.zip',
                          f'reference_C_true_age/seed_{seed}.zip')
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Failed to verify the final result archive.')
    temporary.replace(result_zip)
    print(f'Completed: {len(seeds)} zero-age episodes; results saved at:', result_zip, flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
