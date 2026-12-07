# ArmDream-MPPI

[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c.svg)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1-0077b6.svg)](https://mujoco.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-ff7c00.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**简体中文** | [English](README_en.md)

**面向 7 自由度 Franka Emika Panda 机械臂非抓握操作的原生 PyTorch 双卡异步潜空间世界模型（`TD-MPC2 + 平滑批量 MPPI + stop_gradient 视觉脑内推演解码器`）与实时 Gradio 交互控制台。**

![ArmDream-MPPI 棚拍真实画面与 5 步脑内推演总览](assets/v3_studio_dream_frame.png)

---

## 核心特性

- **原生 PyTorch 混合潜空间世界模型（无重型外部 RL 框架依赖）**：
  - **控制与动力学主干（TD-MPC2）**：SimNorm 隐空间（$z_t \in \mathbb{R}^{256}$）、带 EMA 时序一致性的多步潜空间动力学 $d_\theta(z_t, a_t)$、Two-Hot / SymLog 分布奖励预测、基于 `torch.bmm` 融合加速的 5-Q 集成网络（`BatchedEnsembleMLP`）以及策略先验 $\pi_\theta(z_t)$。
  - **解耦 `stop_gradient` 视觉“脑内推演”解码器**：将 MPPI 规划出的未来潜状态序列 $\hat{z}_{t+1 \dots t+H}$ 实时解码为清晰的 64×64 RGB 未来想象帧 $\hat{I}_{t+1 \dots t+H}$，且通过梯度截断避免像素重建损失污染控制动力学（已通过消融实验定量验证）。
  - **解耦 `stop_gradient` 3D 位姿探针（Pose Probe）**：从潜状态预测物体与末端位置，同时驱动实时 **MPPI 战术轨迹俯视图** 与 **推理时零样本重规划（Zero-Shot Test-Time Replanning）**（无需重训即可临时放置虚拟禁区或改目标）。
  - **平滑批量 MPPI（Smooth Batched MPPI）**：GPU 批量规划 + 动作平滑正则（`smoothness_coef`）+ 独立逐种子 `torch.Generator` 随机数隔离（比特级可复现评测）。

- **双卡异步工作站训练引擎（实测环境：`2 × RTX 2080 Ti + 112 GB RAM`）**：
  - **CPU（`SubprocVecEnv`）**：8 进程并行 MuJoCo 独立 OpenGL 上下文渲染，67-Mesh 官方 Franka Panda 场景吞吐达 **320+ env-steps/sec**。
  - **内存（`SharedReplayBuffer`）**：跨进程锁保护的零拷贝 `multiprocessing.shared_memory` 序列环形缓冲（加锁采样均值 `0.21 ms`，65 倍并发回环覆盖 **0 撕裂样本**），配合无封顶单调 `valid_transitions` 计数驱动 UTD 调度。
  - **GPU 0（Actor + 批量 MPPI + UI）与 GPU 1（FP16 AMP Learner）**：双卡并发执行，支持动态 `min_utd / max_utd` 控速，并分别记录 `learner_grad_steps` 与 `actor_synced_grad_step`。

---

## 官方 67-Mesh Franka Panda 棚拍 4 任务基准

基于 `mujoco.MjSpec` 集成 Google DeepMind `mujoco_menagerie` 官方 67-Mesh **Franka Emika Panda**（7 自由度阻尼最小二乘逆解 DLS-IK + 零空间姿态保持），配备深灰哑光工业工作台、三点棚拍软阴影布光与 4 机位相机（`iso_cam`、`front_cam`、`top_cam`、`wrist_cam`）：

| 任务 | 说明 |
| :--- | :--- |
| **`push_t`** | 3D 桌面推 T 块对齐（同时对齐位置与偏航角，顶部与目标区带白色朝向对齐条）。 |
| **`obstacle_push`** | 绕障推物：推动方块绕过桌面中央红色立柱进入目标区域。 |
| **`slide_shoot`** | 动态冰球滑击：目标区在机械臂可达范围之外，需借瞬时冲量击打滑行入洞。 |
| **`clear_push`** | 多物体清障：先推开占位的重型阻挡块，再将目标方块推入目标区。 |

![Franka Panda 4 任务棚拍总览](assets/env_previews.png)

### 真实 vs 脑内推演实时动图（`final_push_t` 与 `final_obstacle_push`）

| Push-T 3D（MPPI H=5 实时脑内推演） | Obstacle-Push（绕过中央障碍柱） |
| :---: | :---: |
| ![Push-T 推演动图](assets/final_push_t_dream.gif) | ![Obstacle-Push 推演动图](assets/final_obstacle_push_dream.gif) |

---

## 实验结果与消融分析

以下终版评测均采用 **20 个固定未知种子**、**独立隔离的 MPPI `torch.Generator` 随机流**，并报告同一权重下的 **同种子配对差值（Paired ΔReturn）**。

### 1. 同权重 MPPI 组件归因（零撕裂锁保护底座 + 棚拍 `iso_cam`）

修复跨进程回放缓冲撕裂后，5 步开环动力学预测漂移大幅下降（`ObjXY_Err` 仅 **`2.14 → 2.42 cm`**，`Reward MAE` 仅 **`0.135 ~ 0.147`**，`Latent L2` 降至 **`0.303 → 0.712`**），使 **完整 `MPPI H=5 (Full)`** 在两个任务上均取得第一：

#### `final_push_t`（20 固定未知种子）
| 变体 | 回报 (mean ± std) | 配对 ΔReturn | 成功率 | 最终距离 | 规划耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Policy-Only` | `134.0 ± 135.9` | `+0.0` | `5.0%` | `15.3 cm` | `2.4 ms` |
| `MPPI H=1` | `136.3 ± 138.3` | `+2.3` | `5.0%` | `15.2 cm` | `26.0 ms` |
| `MPPI H=3` | `134.1 ± 138.6` | `+0.1` | `5.0%` | `15.4 cm` | `51.7 ms` |
| **`MPPI H=5 (Full)`** | **`160.7 ± 177.3`** | **`+26.7`** | **`15.0%`**（Policy-Only 3 倍） | **`14.8 cm`** | `70.8 ms` |
| `MPPI H=5 (No Term-Q)` | `119.1 ± 49.2` | `-14.9` | `5.0%` | `16.0 cm` | `60.8 ms` |
| `MPPI H=5 (No Smooth)` | `141.6 ± 139.5` | `+7.6` | `10.0%` | `15.0 cm` | `66.4 ms` |

#### `final_obstacle_push`（20 固定未知种子）
| 变体 | 回报 (mean ± std) | 配对 ΔReturn | 最终距离 | 规划耗时 |
| :--- | :---: | :---: | :---: | :---: |
| `Policy-Only` | `51.1 ± 31.7` | `+0.0` | `32.8 cm` | `2.3 ms` |
| `MPPI H=1` | `55.1 ± 24.8` | `+4.0` | `30.7 cm` | `30.5 ms` |
| `MPPI H=3` | `66.8 ± 41.5` | `+15.7` | `28.5 cm` | `52.3 ms` |
| **`MPPI H=5 (Full)`** | **`69.7 ± 31.9`** | **`+18.6`**（+36%） | **`26.8 cm`** | `68.0 ms` |
| `MPPI H=5 (No Term-Q)` | `58.0 ± 33.1` | `+6.9` | `31.3 cm` | `62.2 ms` |
| `MPPI H=5 (No Smooth)` | `61.8 ± 28.3` | `+10.7` | `28.8 cm` | `66.1 ms` |

### 2. 核心对照与消融结论

- **World Model + MPPI vs 无模型 SAC / DrQ-v2**：在相同 50 条热启动演示的视觉 Push-T 上，Vision WM+MPPI 最高达到 **25%（20 种子）/ 30%（10 种子）** 成功率，显著高于 SAC / DrQ-v2 的 **5%（20 种子）/ 0%（10 种子）**。
- **`stop_gradient` vs 联合梯度视觉解码器**：取消梯度截断（`--joint-decoder`）后，像素重建梯度明显干扰动力学表征（`WM Loss` 从 `0.042` 恶化至 `0.058`，`Pose MSE` 从 `0.0069` 恶化至 `0.0091`）。
- **相机视角消融（`iso_cam` vs `top_cam`）**：正上方 `top_cam` 在推物接触瞬间被 Panda 手腕与小臂严重遮挡，导致 `ObjXY_Err` 从 `2.14 cm` 翻倍恶化至 `4.99 cm`，验证斜 3/4 视角 `iso_cam` 为更优单相机方案。

| 学习曲线全对比（WM+MPPI vs Policy-Only vs SAC 与消融） | 20 种子汇总与 Zero-Shot 避障评测 |
| :---: | :---: |
| ![v2 学习曲线](assets/v2_learning_curves.png) | ![v2 评测汇总](assets/v2_benchmark_summary.png) |

---

## 项目结构

```text
ArmDream-MPPI/
├── envs/
│   ├── studio_scene.py         # 官方 67-Mesh Franka Panda + 工业棚拍工作台 (MjSpec)
│   ├── panda_tasks.py          # 7-DoF DLS-IK + 4 任务环境 + 原子 set_goal()
│   ├── vec_env.py              # 多进程向量化环境 SubprocVecEnv (Windows/Linux 原生)
│   └── demo_script.py          # 启发式与 State-Teacher 冷启动演示采集器
├── world_model/
│   ├── layers.py               # SimNorm, NormedLinear, Two-Hot/SymLog, BatchedEnsembleMLP
│   ├── model.py                # 混合 TD-MPC2 + Stop-Grad 视觉解码器与 3D Pose Probe
│   ├── mppi.py                 # GPU 批量平滑 MPPI + Zero-Shot 代价 + 独立随机流
│   └── trainer.py              # FP16 AMP 训练器 + _foreach_lerp_ EMA + 梯度消融开关
├── engine/
│   ├── shm_buffer.py           # 跨进程锁保护零拷贝 SharedMemory 序列环形缓冲
│   ├── dual_gpu_engine.py      # GPU 0 Actor/MPPI + GPU 1 FP16 Learner 异步引擎
│   ├── telemetry.py            # 双卡与内存实时遥测
│   └── baselines/sac.py        # Model-Free SAC / DrQ-v2 对照基线
├── ui/
│   └── app.py                  # Gradio v3 实时“脑内推演”交互控制台
├── scripts/
│   ├── fetch_panda_assets.py   # 一键下载官方 Google DeepMind Menagerie Franka Panda 网格
│   ├── test_fixes.py           # 并发回环撕裂、set_goal 原子性与 RNG 隔离回归测试
│   ├── diagnose_mppi.py        # 20 种子配对 MPPI 归因与多步开环预测误差诊断
│   └── benchmark_v2.py         # 多模型 20 种子与 Zero-Shot 基准测试脚本
├── train.py                    # 双卡异步世界模型训练入口
├── train_sac.py                # SAC / DrQ-v2 基线训练入口
├── eval_viz.py                 # 对比曲线绘制与 Real-vs-Dream GIF 录制
└── launch_ui.bat               # Windows 一键启动 Gradio 控制台
```

---

## 快速开始

### 1. 安装依赖（推荐使用 `uv`）
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e .
```

### 2. 下载官方 Franka Emika Panda 3D 网格
一键从 Google DeepMind `mujoco_menagerie` 拉取 67 个官方 `.obj`/`.stl` 模型到 `envs/assets/franka_emika_panda/`（若跳过则自动使用内置胶囊体回退模型）：
```powershell
.\.venv\Scripts\python.exe scripts\fetch_panda_assets.py
```

### 3. 运行回归测试与环境校验
```powershell
.\.venv\Scripts\python.exe scripts\test_fixes.py
.\.venv\Scripts\python.exe scripts\verify_all.py
```

### 4. 启动实时「Robot's Dream」Gradio 交互控制台
直接双击 `launch_ui.bat` 或运行：
```powershell
.\.venv\Scripts\python.exe ui\app.py --port 7860
```
浏览器打开 `http://127.0.0.1:7860`，即可自由切换 4 机位视角（含 `wrist_cam`）、在俯视战术图上**鼠标直接点击放置虚拟禁区或零样本新目标**、施加物理外力扰动，并一键生成三合一连续 MP4 回放。

### 5. 训练与诊断命令
```powershell
# 双卡异步训练 Push-T 视觉世界模型（棚拍 iso_cam + H=3）
.\.venv\Scripts\python.exe -u train.py --obs-mode vision --camera-name iso_cam --frame-stack 1 --horizon 3 --demo-episodes 60 --tasks push_t --min-utd 0.40 --total-steps 64000 --run-name final_push_t

# 双卡异步训练 Obstacle-Push 绕障视觉世界模型
.\.venv\Scripts\python.exe -u train.py --obs-mode vision --camera-name iso_cam --frame-stack 1 --horizon 3 --demo-episodes 60 --tasks obstacle_push --min-utd 0.40 --total-steps 64000 --run-name final_obstacle_push

# 运行 20 固定种子隔离 RNG 配对 MPPI 归因与开环漂移诊断
.\.venv\Scripts\python.exe -u scripts\diagnose_mppi.py --ckpt runs\final_push_t\best.pt --task push_t --seeds 20 --out runs\final_diagnosis_push_t.json
```

---

## 致谢与许可

- 本项目代码采用 [MIT License](LICENSE) 开源。
- 官方 Franka Emika Panda 3D 网格通过 `scripts/fetch_panda_assets.py` 获取自 [Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)（Apache-2.0）。
- 潜空间世界模型主干算法受 [TD-MPC2](https://github.com/nicklashansen/tdmpc2) 启发。
