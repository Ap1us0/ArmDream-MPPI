# ArmDream-MPPI

[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c.svg)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1-0077b6.svg)](https://mujoco.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-ff7c00.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[简体中文](README.md) | **English**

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

### 2. Key Ablation Findings

- **World Model + MPPI vs Model-Free SAC/DrQ-v2**: On identical 50-demo warm-start Push-T runs, Vision WM+MPPI reached up to **25% (20-seed) / 30% (10-seed)** success vs **5% (20-seed) / 0% (10-seed)** for SAC/DrQ-v2.
- **`stop_gradient` vs Joint-Gradient Visual Decoder**: Joint pixel-reconstruction gradients degraded `WM Loss` (`0.042 → 0.058`) and `Pose MSE` (`0.0069 → 0.0091`).
- **Viewpoint Ablation (`iso_cam` vs `top_cam`)**: Overhead `top_cam` suffered severe Panda arm/wrist occlusion during pushing (`ObjXY_Err`: `4.99 cm` vs `2.14 cm` for angled 3/4 `iso_cam`).

| Learning Curves | 20-Seed Summary & Zero-Shot Replanning |
| :---: | :---: |
| ![v2 Learning Curves](assets/v2_learning_curves.png) | ![v2 Benchmark Summary](assets/v2_benchmark_summary.png) |

---

## Quickstart

```powershell
# 1. Install dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e .

# 2. Fetch official Franka Panda meshes (Google DeepMind MuJoCo Menagerie)
.\.venv\Scripts\python.exe scripts\fetch_panda_assets.py

# 3. Run regression tests & launch Gradio Dream Console
.\.venv\Scripts\python.exe scripts\test_fixes.py
.\.venv\Scripts\python.exe ui\app.py --port 7860
```

## License

MIT License. Official Franka Emika Panda meshes are fetched from [Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0).
