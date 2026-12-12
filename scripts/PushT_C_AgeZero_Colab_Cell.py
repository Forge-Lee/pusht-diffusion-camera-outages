"""Run in Colab; restore the original environment and reuse the completed C model."""
from pathlib import Path
import base64
import hashlib
import io
import json
import os
import signal
import shutil
import subprocess
import sys
from zipfile import ZipFile

AGEZERO_RUN_NAME = 'c_age_zero_fixed60_t4_v1'
AGEZERO_SOURCE_RUN_NAME = 'c_age_fixed60_t4_v1'
AGEZERO_EPISODES = 50
AGEZERO_FIRST_SEED = 2000
AGEZERO_RELEASE_GPU_WHEN_DONE = False


def agezero_run_stream(command, env=None, cwd=None):
    """Stream output and stop the complete process group when interrupted."""
    process = subprocess.Popen([str(value) for value in command], env=env, cwd=cwd,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        start_new_session=True)
    try:
        for line in process.stdout:
            print(line, end='', flush=True)
        if process.wait():
            raise RuntimeError('Command failed; inspect the output above. Completed Drive results are retained.')
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise
    finally:
        process.stdout.close()


def agezero_restore_environment(project, root, source, helper_sources):
    """Restore only evaluation dependencies; never invoke a training script."""
    if not Path('/content/drive/MyDrive').is_dir():
        from google.colab import drive
        drive.mount('/content/drive')
    archive_path = project / 'pusht_colab_assets.zip'
    required = [archive_path, source / 'C_pretrained_model/model.safetensors',
                source / 'evaluation/experiment.json', source / 'evaluation/summary.json']
    for path in required:
        if not path.is_file():
            raise FileNotFoundError('Required existing input not found: ' + str(path))
    if json.loads((source / 'evaluation/summary.json').read_text()).get('status') != 'complete':
        raise RuntimeError('The source C evaluation must be complete before reusing its results.')
    if not shutil.which('nvidia-smi'):
        raise RuntimeError('Select a T4 GPU runtime in Colab, then run this same cell again.')
    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    expected_gpu = json.loads((source / 'evaluation/experiment.json').read_text())['specification']['runtime']['gpu']
    if expected_gpu not in gpu:
        raise RuntimeError('This comparison expects ' + expected_gpu + '; the connected GPU is ' + gpu
                           + '. Select T4 and rerun this cell; no baseline rerun is needed.')
    print('Connected GPU:', gpu, flush=True)
    print('Restoring the original evaluation environment; no training will run.', flush=True)
    helpers = root / 'age_zero_helpers'
    for name, source_code in helper_sources.items():
        destination = helpers / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file() or destination.read_text() != source_code:
            destination.write_text(source_code)
    with ZipFile(archive_path) as archive:
        key = hashlib.sha256(archive.read('assets_manifest.json')
                             + archive.read('environment.json')).hexdigest()[:12]
    shared_root = Path('/content/pusht_colab')
    assets, venv = shared_root / ('assets_' + key), shared_root / ('venv_' + key)
    env = {**os.environ, 'PYTHONHASHSEED': '0', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
           'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'SDL_VIDEODRIVER': 'dummy',
           'SDL_AUDIODRIVER': 'dummy', 'PYGAME_HIDE_SUPPORT_PROMPT': '1', 'WANDB_MODE': 'disabled'}
    agezero_run_stream([sys.executable, helpers / 'prepare_colab.py', '--archive', archive_path,
                       '--assets', assets, '--venv', venv], env=env)
    python = venv / 'bin/python'
    if not python.is_file():
        raise RuntimeError('Environment restoration did not produce the expected Python executable.')
    env.update(PYTHONPATH=str(assets / 'lerobot_repo') + os.pathsep + str(helpers), HF_HUB_OFFLINE='1')
    return python, helpers, assets, env


agezero_project = Path(globals().get('PROJECT', '/content/drive/MyDrive/PushT_Project'))
agezero_source = agezero_project / 'results' / AGEZERO_SOURCE_RUN_NAME
agezero_root = Path(globals().get('ROOT', '/content/pusht_c_colab'))
agezero_output = agezero_project / 'results' / AGEZERO_RUN_NAME
agezero_tools = agezero_root / 'age_zero_tools'
agezero_tools.mkdir(parents=True, exist_ok=True)
print('C checkpoint and correct-age results:', agezero_source, flush=True)
print('New work: 50 zero-age outage episodes by default; no training or A/B reruns.', flush=True)
print('Output folder:', agezero_output, flush=True)

source_dir = Path(__file__).resolve().parents[1] / 'helpers'
agezero_original_helpers = {name: (source_dir/name).read_text() for name in ['prepare_colab.py', 'age_policy.py', 'eval_c.py', 'run_c_experiments.py', 'run_colab_experiments.py', 'run_fixed_outage.py', 'support/eval_frame_loss.py', 'support/run_deterministic.py']}
PYTHON, HELPERS, ASSETS, ENV = agezero_restore_environment(
    agezero_project, agezero_root, agezero_source, agezero_original_helpers)

AGEZERO_SCRIPTS = {name: (source_dir/name).read_text() for name in ['eval_c_age_zero.py', 'run_age_zero.py']}

for agezero_name, agezero_source_code in AGEZERO_SCRIPTS.items():
    (agezero_tools / agezero_name).write_text(agezero_source_code)

agezero_command = [str(PYTHON), str(agezero_tools / 'run_age_zero.py'),
    '--source', str(agezero_source), '--helpers', str(HELPERS), '--assets', str(ASSETS),
    '--output', str(agezero_output), '--work', str(agezero_root / 'age_zero_work'),
    '--model-cache', str(agezero_root / 'evaluation_work/C_pretrained_model'),
    '--episodes', str(AGEZERO_EPISODES), '--first-seed', str(AGEZERO_FIRST_SEED)]
agezero_env = dict(ENV)
agezero_env['PYTHONPATH'] = os.pathsep.join(
    [str(Path(ASSETS) / 'lerobot_repo'), str(HELPERS), str(agezero_tools)])
agezero_run_stream(agezero_command, env=agezero_env, cwd=Path(ASSETS) / 'lerobot_repo')

agezero_summary = json.loads((agezero_output / 'summary.json').read_text())
if agezero_summary['status'] != 'complete' or not (agezero_output / 'results.zip').is_file():
    raise RuntimeError('The final results have not been saved completely; keeping the runtime connected.')
print('ALL DONE. Download this file from Drive after waking up:', agezero_output / 'results.zip', flush=True)
if AGEZERO_RELEASE_GPU_WHEN_DONE:
    print('Results saved. Requesting runtime release; the expected next state is Disconnected.', flush=True)
    try:
        from google.colab import runtime as agezero_colab_runtime
        agezero_colab_runtime.unassign()
    except Exception as agezero_release_error:
        print('Automatic release could not be confirmed. Use Runtime > Disconnect and delete runtime.',
              type(agezero_release_error).__name__, str(agezero_release_error), flush=True)
