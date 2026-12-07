# ArmDream-MPPI

[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c.svg)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1-0077b6.svg)](https://mujoco.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-ff7c00.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Native PyTorch Dual-GPU Asynchronous Latent World Model (`TD-MPC2 + Smooth Batched MPPI + Stop-Gradient Visual Dream Decoder`) for 7-DoF Franka Emika Panda Non-Prehensile Manipulation in MuJoCo.**

![ArmDream-MPPI Studio Real vs 5-Step Robot's Dream](assets/v3_studio_dream_frame.png)

---

## Overview

`ArmDream-MPPI` is a from-scratch, dependency-light PyTorch implementation of a **hybrid latent world model** paired with a **Windows-native dual-GPU asynchronous training engine** and an interactive **real-time "Robot's Dream" Gradio console**:

- **Hybrid TD-MPC2 World Model (Native PyTorch)**:
  - **Control & Dynamics Core**: SimNorm latent space ($z_t \in \mathbb{R}^{256}$), multi-step latent dynamics $d_\theta(z_t, a_t)$ with EMA temporal consistency, Two-Hot / SymLog distributional Reward & fused `torch.bmm` 5-Q Ensemble (`BatchedEnsembleMLP`), and Policy Prior $\pi_\theta(z_t)$.
  - **Detached `stop_gradient` Visual Dream Decoder**: Decodes imagined future latent rollouts $\hat{z}_{t+1 \dots t+H} \to \hat{I}_{t+1 \dots t+H}$ into crisp 64×64 RGB **"Robot's Dream"** frames **without** letting pixel reconstruction loss degrade control dynamics (quantitatively verified via ablation).
  - **Detached `stop_gradient` 3D Pose Probe**: Predicts object & end-effector coordinates from imagined latents, powering both the live **MPPI Tactical Trajectory Map** and **Zero-Shot Test-Time Replanning** (virtual keep-out obstacles & custom goal overrides without retraining).
  - **Smooth Batched MPPI**: GPU-batched planning with action smoothness regularization (`smoothness_coef`) and isolated per-seed `torch.Generator` RNG for bit-exact reproducible evaluation.

- **Workstation Dual-GPU Asynchronous Engine (`2 × RTX 2080 Ti + 112 GB RAM`)**:
  - **CPU (`SubprocVecEnv`)**: 8 parallel MuJoCo workers with independent OpenGL contexts (**320+ env-steps/sec** RGB throughput with 67-mesh Franka Panda).
  - **RAM (`SharedReplayBuffer`)**: Lock-protected, zero-copy `multiprocessing.shared_memory` sequence ring buffer (`0.21 ms` locked batch sampling, **0 torn cross-episode batches** across 65× ring wraparound) + uncapped monotonic `valid_transitions` counter for UTD scheduling.
  - **GPU 0 (`Actor + Batched MPPI + UI`)** & **GPU 1 (`FP16 AMP Learner`)**: Concurrent actor-learner execution with dynamic `min_utd / max_utd` throttling and separate `learner_grad_steps` / `actor_synced_grad_step` checkpoint accounting.

---

## Studio Franka Panda 4-Task Suite

Built with `mujoco.MjSpec` over the official Google DeepMind `mujoco_menagerie` 67-mesh **Franka Emika Panda** (7-DoF Damped Least Squares IK + nullspace posture control), dark-slate industrial workbench, 3-point studio lighting, and 4 cameras (`iso_cam`, `front_cam`, `top_cam`, `wrist_cam`):

| Task | Description |
| :--- | :--- |
| **`push_t`** | 3D tabletop Push-T alignment (position + yaw orientation with matching alignment stripes). |
| **`obstacle_push`** | Push a cube around a central anodized obstacle pillar into the target zone. |
| **`slide_shoot`** | Dynamic air-hockey strike: propel a low-friction puck into a distant goal **outside** arm reach. |
| **`clear_push`** | Multi-object manipulation: clear a heavy blocker cube from the goal, then push the target cube in. |

![Franka Panda 4-Task Studio Suite](assets/env_previews.png)

### Real-vs-Dream Rollouts (`final_push_t` & `final_obstacle_push`)

| Push-T 3D (with mid-episode impulse disturbance) | Obstacle-Push (around central pillar) |
| :---: | :---: |
| ![Push-T Dream](assets/final_push_t_dream.gif) | ![Obstacle-Push Dream](assets/final_obstacle_push_dream.gif) |

---

## Experimental Results

All final evaluations use **20 fixed unseen seeds**, **isolated per-seed MPPI `torch.Generator` RNG**, and **paired differences** against `Policy-Only` on the exact same checkpoint.

### 1. Paired-Seed MPPI Attribution (Lock-Protected SHM Buffer, Studio `iso_cam`)

Fixing cross-process ring-buffer tearing reduced 5-step open-loop prediction drift (`ObjXY_Err`: **`2.14 → 2.42 cm`**, `Reward MAE`: **`0.135–0.147`**, `Latent L2`: **`0.303 → 0.712`**), making **Full `H=5` MPPI** the #1 performer on both tasks:

#### `final_push_t` (20 Fixed Unseen Seeds)
| Variant | Return (mean ± std) | Paired ΔReturn vs Pi | Success Rate | Final Dist | Plan Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Policy-Only` | `134.0 ± 135.9` | `+0.0` | `5.0%` | `15.3 cm` | `2.4 ms` |
| `MPPI H=1` | `136.3 ± 138.3` | `+2.3` | `5.0%` | `15.2 cm` | `26.0 ms` |
| `MPPI H=3` | `134.1 ± 138.6` | `+0.1` | `5.0%` | `15.4 cm` | `51.7 ms` |
| **`MPPI H=5 (Full)`** | **`160.7 ± 177.3`** | **`+26.7`** | **`15.0%`** (3× Pi) | **`14.8 cm`** | `70.8 ms` |
| `MPPI H=5 (No Term-Q)` | `119.1 ± 49.2` | `-14.9` | `5.0%` | `16.0 cm` | `60.8 ms` |
| `MPPI H=5 (No Smooth)` | `141.6 ± 139.5` | `+7.6` | `10.0%` | `15.0 cm` | `66.4 ms` |

#### `final_obstacle_push` (20 Fixed Unseen Seeds)
| Variant | Return (mean ± std) | Paired ΔReturn vs Pi | Final Dist | Plan Latency |
| :--- | :---: | :---: | :---: | :---: |
| `Policy-Only` | `51.1 ± 31.7` | `+0.0` | `32.8 cm` | `2.3 ms` |
| `MPPI H=1` | `55.1 ± 24.8` | `+4.0` | `30.7 cm` | `30.5 ms` |
| `MPPI H=3` | `66.8 ± 41.5` | `+15.7` | `28.5 cm` | `52.3 ms` |
| **`MPPI H=5 (Full)`** | **`69.7 ± 31.9`** | **`+18.6`** (+36%) | **`26.8 cm`** | `68.0 ms` |
| `MPPI H=5 (No Term-Q)` | `58.0 ± 33.1` | `+6.9` | `31.3 cm` | `62.2 ms` |
| `MPPI H=5 (No Smooth)` | `61.8 ± 28.3` | `+10.7` | `28.8 cm` | `66.1 ms` |

### 2. Key Ablation Findings (Controlled Vision Benchmarks)

- **World Model + MPPI vs Model-Free SAC/DrQ-v2**: On identical 50-demo warm-start Push-T runs, Vision WM+MPPI reached up to **25% (20-seed) / 30% (10-seed)** success vs **5% (20-seed) / 0% (10-seed)** for SAC/DrQ-v2.
- **`stop_gradient` vs Joint-Gradient Visual Decoder**: Allowing pixel reconstruction gradients into the dynamics backbone degraded `WM Loss` (`0.042 → 0.058`) and `Pose MSE` (`0.0069 → 0.0091`), validating our detached decoder design.
- **Viewpoint Ablation (`iso_cam` vs `top_cam`)**: Overhead `top_cam` suffered severe Panda arm/wrist occlusion during pushing (`ObjXY_Err`: `4.99 cm` vs `2.14 cm` for angled 3/4 `iso_cam`).

| Learning Curves (WM+MPPI vs Policy-Only vs SAC & Ablations) | 20-Seed Summary & Zero-Shot Replanning |
| :---: | :---: |
| ![v2 Learning Curves](assets/v2_learning_curves.png) | ![v2 Benchmark Summary](assets/v2_benchmark_summary.png) |

---

## Project Structure

```text
ArmDream-MPPI/
├── envs/
│   ├── studio_scene.py         # 67-mesh Menagerie Franka Panda + studio workbench (MjSpec)
│   ├── panda_tasks.py          # 7-DoF DLS-IK + 4 tasks + atomic set_goal()
│   ├── vec_env.py              # Multiprocessing SubprocVecEnv (Windows & Linux native)
│   └── demo_script.py          # Heuristic & State-Teacher warm-start demo collectors
├── world_model/
│   ├── layers.py               # SimNorm, NormedLinear, Two-Hot/SymLog, BatchedEnsembleMLP
│   ├── model.py                # Hybrid TD-MPC2 + Stop-Grad Visual Dream Decoder & Pose Probe
│   ├── mppi.py                 # GPU-Batched Smooth MPPI + Zero-Shot Cost + Isolated RNG
│   └── trainer.py              # FP16 AMP Trainer + _foreach_lerp_ EMA + Decoder Grad Toggle
├── engine/
│   ├── shm_buffer.py           # Lock-protected zero-copy SharedMemory sequence Ring Buffer
│   ├── dual_gpu_engine.py      # GPU 0 Actor/MPPI + GPU 1 FP16 Learner Async Engine
│   ├── telemetry.py            # Live Dual-GPU & RAM telemetry
│   └── baselines/sac.py        # Model-Free SAC / DrQ-v2 comparison baseline
├── ui/
│   └── app.py                  # Gradio v3 Real-Time "Robot's Dream" Interactive Console
├── scripts/
│   ├── fetch_panda_assets.py   # Downloads official Google DeepMind Menagerie Franka Panda meshes
│   ├── test_fixes.py           # Concurrency, set_goal atomicity, & RNG isolation regression tests
│   ├── diagnose_mppi.py        # 20-seed paired MPPI attribution & open-loop drift diagnosis
│   └── benchmark_v2.py         # Multi-model 20-seed & Zero-Shot benchmark suite
├── train.py                    # Dual-GPU World Model trainer
├── train_sac.py                # Model-Free SAC / DrQ-v2 trainer
├── eval_viz.py                 # Curve plotter & Real-vs-Dream GIF recorder
└── launch_ui.bat               # One-click Windows Gradio launcher
```

---

## Quickstart

### 1. Install Dependencies (Recommended: `uv`)
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e .
```

### 2. Fetch Official Franka Emika Panda Meshes
Downloads the 67 official `.obj`/`.stl` meshes from Google DeepMind's `mujoco_menagerie` into `envs/assets/franka_emika_panda/` (a built-in capsule fallback is used automatically if omitted):
```powershell
.\.venv\Scripts\python.exe scripts\fetch_panda_assets.py
```

### 3. Run Regression & Verification Suite
```powershell
.\.venv\Scripts\python.exe scripts\test_fixes.py
.\.venv\Scripts\python.exe scripts\verify_all.py
```

### 4. Launch the Real-Time "Robot's Dream" Gradio Console
Double-click `launch_ui.bat` or run:
```powershell
.\.venv\Scripts\python.exe ui\app.py --port 7860
```
Open `http://127.0.0.1:7860` to switch between 4 studio cameras (including `wrist_cam`), click directly on the Tactical Map to place Zero-Shot virtual keep-out obstacles or custom goals, apply physical impulse disturbances, and record full Real+Tactical+Dream MP4 episodes.

### 5. Train & Diagnose
```powershell
# Train Studio Vision World Model on Push-T (Dual-GPU Async, iso_cam, H=3)
.\.venv\Scripts\python.exe -u train.py --obs-mode vision --camera-name iso_cam --frame-stack 1 --horizon 3 --demo-episodes 60 --tasks push_t --min-utd 0.40 --total-steps 64000 --run-name final_push_t

# Train on Obstacle-Push
.\.venv\Scripts\python.exe -u train.py --obs-mode vision --camera-name iso_cam --frame-stack 1 --horizon 3 --demo-episodes 60 --tasks obstacle_push --min-utd 0.40 --total-steps 64000 --run-name final_obstacle_push

# Run 20-Seed Paired MPPI Attribution & Open-Loop Drift Diagnosis
.\.venv\Scripts\python.exe -u scripts\diagnose_mppi.py --ckpt runs\final_push_t\best.pt --task push_t --seeds 20 --out runs\final_diagnosis_push_t.json
```

---

## Credits & License

- Code released under the [MIT License](LICENSE).
- Official Franka Emika Panda 3D meshes fetched via `scripts/fetch_panda_assets.py` are from [Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0).
- World model backbone inspired by [TD-MPC2](https://github.com/nicklashansen/tdmpc2).
