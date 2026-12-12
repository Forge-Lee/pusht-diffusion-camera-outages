# Does Image Age Help a Diffusion Policy Act Through Camera Outages?

UC San Diego · ECE 285: Deep Generative Models · Yutao Li

In simulated Push-T, we freeze the last camera image while the pusher position and the simulator continue to update. We ask whether a visual Diffusion Policy benefits from knowing how many control steps have passed since each image was acquired. The intervention changes the **conditioning of the action denoiser**, not the diffusion noise schedule.

**Finding.** With one 60-step outage and the same 50 initial states, adding image age to burst augmentation changed success by **+16, −4, and +8 percentage points** across three fine-tuning seeds. For the first checkpoint, hiding age only during the outage changed **19/50** paired outcomes (10 true-age-only successes; 9 hidden-age-only successes). The policy used the signal, but the success advantage did not persist across all training runs.

## Where to look

| Report experiment | Implementation | Entry point |
|---|---|---|
| §4.1: pretrained policy, sporadic vs. burst loss | [Frame replacement and mask generation](helpers/support/eval_frame_loss.py); [deterministic launcher](helpers/support/run_deterministic.py) | See pretrained evaluation below |
| §4.2: A (clean) vs. B (burst augmentation) | [Seed-3001 launcher](scripts/train_ab.py); [training augmentation](helpers/support/train_pusht_burst.py) | [A/B evaluation notebook](notebooks/PushT_AB_Fixed60_Colab.ipynb) |
| §4.2: C (B plus image age) | [Two-slot image ages](helpers/age_dataset.py); [age-conditioned denoiser](helpers/age_policy.py); [training](helpers/train_c.py) | [C training and evaluation](notebooks/PushT_C_Age_Colab.ipynb) |
| §4.3: matched B/C retraining | [Paired training](helpers/train_pair.py); [runner](helpers/replicate.py) | [Replication notebook](notebooks/PushT_Final_BC_Replicates.ipynb) |
| §4.4: inference with both ages set to zero | [Zero-age evaluator](helpers/eval_c_age_zero.py) | [Colab cell script](scripts/PushT_C_AgeZero_Colab_Cell.py) |
| §4.4: hide age only during the freeze | [Age intervention](helpers/eval_hidden.py); [paired audit](helpers/run_hidden.py) | [Outage-only notebook](notebooks/PushT_OutageOnly_Age_Ablation.ipynb) |

**Protocol.** The policy observes two images, denoises a 16-step action sequence and executes eight actions before replanning. Under **Fixed-60**, steps 0–15 are fresh, steps 16–75 repeat the image from step 15, and step 76 recovers. With a working camera the usual age pair is [1, 0]. The outage-only ablation supplies that nominal pair during the freeze and restores the actual ages on recovery. Environment seeds 1000–1019 form the exploratory screen; 2000–2049 form the main paired evaluation. Training seeds 3001, 3002 and 3003 refer to separate fine-tuning runs.

## Quick check (CPU, no checkpoints)

From the root of this repository, with Python 3.11 and NumPy installed:

```bash
PYTHONPATH=helpers/support python -m unittest discover -s tests -v
```

These tests cover loss placement, hold-last-frame behavior, RNG isolation, early termination and a stubbed rollout. They do not train or evaluate a neural network.

## Run the experiments

**Inputs.** Use [LeRobot at 3c0a209](https://github.com/huggingface/lerobot/tree/3c0a209), the [visual Push-T pretrained checkpoint](https://huggingface.co/lerobot/diffusion_pusht), and the [Push-T demonstrations](https://huggingface.co/datasets/lerobot/pusht) in their **v2.0 video-backed layout** (206 episodes, 25,650 frames; historical dataset revision prefix `cd72c6f`). In a separate LeRobot clone, check out commit `3c0a209` and install its project and Push-T dependencies in an environment with CUDA-enabled PyTorch, gym-pusht and PyAV. The historical environment used Python 3.11 and Tesla T4 for the main comparisons. The [tested core package versions](configs/tested-constraints.txt) include PyTorch 2.7.1 (CUDA 12.6 build), Gymnasium 0.29.1, and Diffusers 0.32.2. They are constraints, not an exhaustive lockfile. Current LeRobot releases have a different API. Use local snapshots of the checkpoint and dataset; this repository contains code and configuration only.

Set four absolute paths in the shell running that environment:

```bash
export PROJECT=/path/to/pusht-diffusion-camera-outages
export LEROBOT_REPO=/path/to/legacy-lerobot
export BASE=/path/to/original/diffusion_pusht    # contains config.json and model.safetensors
export DATA_HOME=/path/to/dataset-cache         # contains lerobot/pusht/meta/info.json
export RUNS=/path/to/new/pusht_runs
export PYTHONPATH="$LEROBOT_REPO:$PROJECT/helpers:$PROJECT/helpers/support"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYTHONHASHSEED=0
```

**1. Pretrained evaluation.** Example for the 50-start Burst-10 comparison (use a new output directory for each condition):

```bash
python "$PROJECT/helpers/support/run_deterministic.py" --entry=frame-loss \
  --loss-mode=burst --missing-frames=60 --burst-length=10 --warmup-steps=16 --rng-mode=paired \
  --policy.path="$BASE" --env.type=pusht --env.episode_length=300 \
  --eval.n_episodes=50 --eval.batch_size=1 --seed=2000 --device=cuda --use_amp=false \
  --output_dir="$RUNS/pretrained_burst10"
```

Use `--loss-mode=clean`, `--loss-mode=random`, or `--loss-mode=burst --burst-length=60` for the other conditions. For the exploratory screen use 20 episodes starting at 1000. The [camera audit](helpers/support/verify_camera_input.py) and [image inspection](helpers/support/inspect_camera_outages.py) scripts inspect recorded rollouts.

**2. Seed-3001 controls and local exports.** A and B start from the same original weights. The [configuration](configs/seed3001.json) specifies 1,000 offline updates, batch size four, Adam and 50 warm-up steps. If you already have compatible A/B run directories, skip training.

```bash
python "$PROJECT/scripts/train_ab.py" --arm A --base-checkpoint "$BASE" --dataset-home "$DATA_HOME" --runs "$RUNS"
python "$PROJECT/scripts/train_ab.py" --arm B --base-checkpoint "$BASE" --dataset-home "$DATA_HOME" --runs "$RUNS"
python "$PROJECT/scripts/pack_datahub.py" --repo "$LEROBOT_REPO" --runs "$RUNS" --output "$RUNS/pusht_colab_assets.zip"
python "$PROJECT/scripts/pack_datahub_c.py" --repo "$LEROBOT_REPO" --runs "$RUNS" \
  --base-checkpoint "$BASE" --dataset-root "$DATA_HOME/lerobot/pusht" --output "$RUNS/pusht_c_training_assets.zip"
```

Run the packers in the *working training environment*: they record the installed dependencies and local LeRobot source. Place the two generated ZIPs in your own Drive at `MyDrive/PushT_Project/` (or update the paths in the notebooks). They are local run inputs, not files to commit.

**3. Colab order.** Select a T4 and run the checkout cell first. Run the A/B notebook (four conditions × 50 starts), then the C notebook (train C and run two conditions × 50). The C notebook reuses A/B episode outputs; keep the Drive result folder names unchanged. The replication notebook uses the same two exports and trains fresh B/C pairs with seeds 3002 and 3003 (200 Fixed-60 episodes in total). It does not need to repeat seed 3001.

**4. Age interventions.** Both reuse the completed C checkpoint and its 50 true-age Fixed-60 episode records. Run the outage-only notebook, or run this command in a Colab code cell after cloning the repository for the all-zero experiment:

```python
%run /content/pusht-diffusion-camera-outages/scripts/PushT_C_AgeZero_Colab_Cell.py
```

Each intervention runs 50 additional episodes. Preserve the reference directory, use separate outputs, and use the same GPU model and software for all paired comparisons. Scripts verify checkpoint, configuration and episode fingerprints. Retraining from the public inputs need not reproduce the original weights bit for bit.

**5. Read your own outputs.** The notebooks generate summaries and per-episode records. To reproduce the paired cross-seed counts and completion-time summaries in §4.3 from the replication outputs:

```bash
python analysis/compare_retraining.py /path/to/results/final_bc_fixed60_replicates_v1
```

The two replications reuse the same initial states. Their 100 B/C pairs are not 100 independent task starts. The completion-time comparison uses only starts for which both policies succeeded.
