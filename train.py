"""Main Training Entrypoint for ArmDream-MPPI (Dual-GPU Async TD-MPC2 + Visual Dream Decoder).

Examples:
  # Phase 1: State-based Golden Baseline on Push-T 3D (Dual-GPU Async)
  .venv/Scripts/python.exe train.py --obs-mode state --tasks push_t --total-steps 40000 --run-name state_push_t

  # Phase 2: Vision World Model + Stop-Grad Dream Decoder on Push-T 3D
  .venv/Scripts/python.exe train.py --obs-mode vision --tasks push_t --total-steps 80000 --run-name vision_push_t

  # Phase 3: Multi-Task Vision World Model across all 4 Franka Panda tasks
  .venv/Scripts/python.exe train.py --obs-mode vision --tasks push_t,obstacle_push,slide_shoot,clear_push --total-steps 160000 --run-name multitask_vision
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time
import mujoco
import numpy as np
import torch

from envs.demo_script import collect_teacher_demos, collect_warmstart_demos
from envs.panda_tasks import FrankaPushEnv, TASK_TO_ID
from envs.studio_scene import PANDA_XML_PATH
from envs.vec_env import SubprocVecEnv
from engine.dual_gpu_engine import DualGPUAsyncEngine
from engine.shm_buffer import BufferSpec
from world_model.model import WorldModel, WorldModelConfig
from world_model.mppi import MPPIConfig, MPPIPlanner
from world_model.trainer import TrainerConfig


@torch.no_grad()
def evaluate_policy(
    model: WorldModel,
    planner: MPPIPlanner,
    eval_envs: dict[str, FrankaPushEnv],
    obs_mode: str,
    device: torch.device,
    episodes_per_task: int = 10,
    max_steps: int = 120,
    use_mppi: bool = True,
    seed_offset: int = 1000,
) -> dict[str, float]:
    """Evaluate model across persistent eval envs with either Full MPPI or Policy-Only."""
    model.eval()
    results: dict[str, float] = {}
    all_returns = []
    all_success = []

    for task_name, env in eval_envs.items():
        tid = TASK_TO_ID[task_name] if model.cfg.num_tasks > 1 else 0
        task_t = torch.tensor([tid], dtype=torch.long, device=device) if model.cfg.num_tasks > 1 else None

        ep_rets = []
        ep_succ = []
        for ep in range(episodes_per_task):
            obs = env.reset(seed=seed_offset + ep * 31)
            planner.reset()
            ep_ret = 0.0
            succ_any = 0.0
            for _ in range(max_steps):
                if obs_mode == "vision":
                    img = torch.from_numpy(obs["image"]).unsqueeze(0).to(device)
                    prop = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
                    z = model.encode(obs_image=img, obs_proprio=prop, task=task_t, augment=False)
                else:
                    st = torch.from_numpy(obs["state"]).unsqueeze(0).to(device)
                    z = model.encode(obs_state=st, task=task_t)

                if use_mppi:
                    act_t, _ = planner.plan(model, z, task=task_t, eval_mode=True)
                else:
                    act_t, _, _ = model.pi(z, task=task_t, deterministic=True)
                action = act_t.squeeze(0).cpu().numpy()
                obs, r, done, info = env.step(action)
                ep_ret += r
                if info["success"] > 0.5:
                    succ_any = 1.0
                if done:
                    break
            ep_rets.append(ep_ret)
            ep_succ.append(succ_any)

        prefix = "mppi" if use_mppi else "pi_only"
        results[f"{prefix}/{task_name}_return"] = float(np.mean(ep_rets))
        results[f"{prefix}/{task_name}_return_std"] = float(np.std(ep_rets))
        results[f"{prefix}/{task_name}_success"] = float(np.mean(ep_succ))
        all_returns.extend(ep_rets)
        all_success.extend(ep_succ)

    prefix = "mppi" if use_mppi else "pi_only"
    results[f"{prefix}/mean_return"] = float(np.mean(all_returns))
    results[f"{prefix}/mean_return_std"] = float(np.std(all_returns))
    results[f"{prefix}/mean_success"] = float(np.mean(all_success))
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ArmDream-MPPI Dual-GPU World Model")
    p.add_argument("--obs-mode", type=str, default="state", choices=["state", "vision"])
    p.add_argument("--camera-name", type=str, default="iso_cam", choices=["iso_cam", "top_cam", "front_cam", "wrist_cam"])
    p.add_argument("--frame-stack", type=int, default=3)
    p.add_argument("--demo-episodes", type=int, default=0, help="Warm-start heuristic episodes per task")
    p.add_argument("--teacher-ckpt", type=str, default="", help="Optional State Teacher ckpt for Teacher->Student distillation")
    p.add_argument("--joint-decoder", action="store_true", help="Ablation: backprop decoder loss into WM")
    p.add_argument("--tasks", type=str, default="push_t", help="Comma-separated task names")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--total-steps", type=int, default=40000)
    p.add_argument("--warmup-steps", type=int, default=3000)
    p.add_argument("--buffer-capacity", type=int, default=200000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--latent-dim", type=int, default=256)
    p.add_argument("--mlp-dim", type=int, default=384)
    p.add_argument("--mppi-samples", type=int, default=256)
    p.add_argument("--mppi-iters", type=int, default=6)
    p.add_argument("--min-utd", type=float, default=0.35)
    p.add_argument("--max-utd", type=float, default=1.5)
    p.add_argument("--sync-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=8000)
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", type=str, default="exp")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in task_list:
        assert t in TASK_TO_ID, f"Invalid task '{t}'"

    # Distribute tasks evenly across parallel MuJoCo workers
    worker_tasks = [task_list[i % len(task_list)] for i in range(args.num_envs)]
    worker_task_ids = np.array([TASK_TO_ID[t] for t in worker_tasks], dtype=np.int64)
    num_tasks = max(len(TASK_TO_ID), 1) if len(task_list) > 1 else 1

    out_dir = Path("runs") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    img_channels = 3 * args.frame_stack if args.obs_mode == "vision" else 3
    wm_cfg = WorldModelConfig(
        obs_mode=args.obs_mode,
        state_dim=FrankaPushEnv.STATE_DIM,
        proprio_dim=FrankaPushEnv.PROPRIO_DIM,
        image_size=64,
        image_channels=img_channels,
        action_dim=FrankaPushEnv.ACTION_DIM,
        pose_probe_dim=FrankaPushEnv.POSE_DIM,
        num_tasks=num_tasks,
        latent_dim=args.latent_dim,
        mlp_dim=args.mlp_dim,
        use_visual_decoder=(args.obs_mode == "vision"),
        use_pose_probe=True,
        camera_name=args.camera_name,
    )
    mppi_cfg = MPPIConfig(
        horizon=args.horizon,
        num_samples=args.mppi_samples,
        iterations=args.mppi_iters,
    )
    trainer_cfg = TrainerConfig(
        lr=args.lr,
        detach_decoder=(not args.joint_decoder),
        use_amp=True,
    )
    buf_spec = BufferSpec(
        capacity=args.buffer_capacity,
        state_dim=FrankaPushEnv.STATE_DIM,
        proprio_dim=FrankaPushEnv.PROPRIO_DIM,
        action_dim=FrankaPushEnv.ACTION_DIM,
        pose_dim=FrankaPushEnv.POSE_DIM,
        image_channels=img_channels,
        image_size=64,
        store_images=(args.obs_mode == "vision"),
    )

    engine = DualGPUAsyncEngine(
        wm_cfg=wm_cfg,
        mppi_cfg=mppi_cfg,
        trainer_cfg=trainer_cfg,
        buf_spec=buf_spec,
        out_dir=out_dir,
        actor_device="cuda:0",
        learner_device="cuda:1",
        batch_size=args.batch_size,
        horizon=args.horizon,
        warmup_steps=args.warmup_steps,
        max_utd=args.max_utd,
        sync_every=args.sync_every,
        seed=args.seed,
    )

    # Persist complete run metadata for full reproducibility
    run_meta = {
        "run_name": args.run_name,
        "scene_version": "studio_menagerie_67mesh" if PANDA_XML_PATH.exists() else "capsule_fallback",
        "args": vars(args),
        "wm_cfg": wm_cfg.__dict__,
        "mppi_cfg": mppi_cfg.__dict__,
        "trainer_cfg": trainer_cfg.__dict__,
        "buf_spec": buf_spec.__dict__,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        },
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    print(
        f"[ArmDream-MPPI] Starting run '{args.run_name}' | scene={run_meta['scene_version']} "
        f"| mode={args.obs_mode} (stack={args.frame_stack}) "
        f"| detach_dec={not args.joint_decoder} | demos/task={args.demo_episodes} | tasks={task_list} "
        f"| envs={args.num_envs} | Actor={engine.actor_device} | Learner={engine.learner_device_str} "
        f"| SHM Buffer={engine.buffer.memory_gb:.2f} GB",
        flush=True,
    )

    if args.demo_episodes > 0:
        if args.teacher_ckpt:
            demo_stats = collect_teacher_demos(
                engine.buffer,
                teacher_ckpt=args.teacher_ckpt,
                tasks=task_list,
                episodes_per_task=args.demo_episodes,
                obs_mode=args.obs_mode,
                frame_stack=args.frame_stack,
                camera_name=args.camera_name,
                max_steps=args.max_steps,
                seed=args.seed + 888,
            )
            tag = "State Teacher Demos"
        else:
            demo_stats = collect_warmstart_demos(
                engine.buffer,
                tasks=task_list,
                episodes_per_task=args.demo_episodes,
                obs_mode=args.obs_mode,
                frame_stack=args.frame_stack,
                camera_name=args.camera_name,
                max_steps=args.max_steps,
                seed=args.seed + 777,
            )
            tag = "Heuristic Demos"
        print(
            f"  >>> [{tag}] {demo_stats['demo_episodes']} eps ({demo_stats['demo_steps']} steps) | "
            f"Ret={demo_stats['demo_return']:.1f} Succ={demo_stats['demo_success']*100:.1f}%",
            flush=True,
        )

    vec_env = SubprocVecEnv(
        tasks=worker_tasks,
        max_steps=args.max_steps,
        render_obs=(args.obs_mode == "vision"),
        image_size=64,
        frame_stack=args.frame_stack,
        camera_name=args.camera_name,
        seed=args.seed,
    )
    eval_envs = {
        t_name: FrankaPushEnv(
            task=t_name,
            max_steps=args.max_steps,
            render_obs=(args.obs_mode == "vision"),
            frame_stack=args.frame_stack,
            camera_name=args.camera_name,
            seed=1000,
        )
        for t_name in task_list
    }
    eval_planner = MPPIPlanner(mppi_cfg, action_dim=wm_cfg.action_dim, device=engine.actor_device)

    engine.start_learner()

    try:
        obs = vec_env.reset()
        # Per-env episode accumulators
        ep_states = [[obs["state"][i]] for i in range(args.num_envs)]
        ep_proprios = [[obs["proprio"][i]] for i in range(args.num_envs)]
        ep_poses = [[obs["pose"][i]] for i in range(args.num_envs)]
        ep_images = [[obs["image"][i]] for i in range(args.num_envs)] if args.obs_mode == "vision" else None
        ep_actions: list[list[np.ndarray]] = [[] for _ in range(args.num_envs)]
        ep_rewards: list[list[float]] = [[] for _ in range(args.num_envs)]
        ep_dones: list[list[float]] = [[] for _ in range(args.num_envs)]

        task_tensor = torch.from_numpy(worker_task_ids).to(engine.actor_device) if num_tasks > 1 else None

        env_steps = 0
        next_eval_step = args.eval_every
        best_eval_return = -1e9
        recent_ep_returns: list[float] = []
        recent_ep_success: list[float] = []
        t0 = time.time()
        last_log_t = t0

        while env_steps < args.total_steps:
            engine.pull_latest_weights()

            # Maintain healthy Replay Ratio (min_utd) using uncapped valid_transitions
            cur_valid = int(engine.valid_transitions_val.value)
            if cur_valid >= args.warmup_steps + 256 and args.min_utd > 0.0:
                target_g = int((cur_valid - args.warmup_steps) * args.min_utd)
                while int(engine.grad_steps_val.value) < target_g:
                    if engine._learner_proc is not None and not engine._learner_proc.is_alive():
                        raise RuntimeError("Learner process exited unexpectedly!")
                    time.sleep(0.01)
                    engine.pull_latest_weights()

            if env_steps < args.warmup_steps:
                actions = np.random.uniform(-1.0, 1.0, size=(args.num_envs, FrankaPushEnv.ACTION_DIM)).astype(np.float32)
            else:
                with torch.no_grad():
                    if args.obs_mode == "vision":
                        img_t = torch.from_numpy(obs["image"]).to(engine.actor_device, non_blocking=True)
                        prop_t = torch.from_numpy(obs["proprio"]).to(engine.actor_device, non_blocking=True)
                        z = engine.actor_model.encode(obs_image=img_t, obs_proprio=prop_t, task=task_tensor, augment=False)
                    else:
                        st_t = torch.from_numpy(obs["state"]).to(engine.actor_device, non_blocking=True)
                        z = engine.actor_model.encode(obs_state=st_t, task=task_tensor)
                    act_t, _ = engine.planner.plan(engine.actor_model, z, task=task_tensor, eval_mode=False)
                    actions = act_t.cpu().numpy()

            next_obs, rewards, dones, infos, final_obs_list = vec_env.step(actions)
            env_steps += args.num_envs
            engine.env_steps_val.value = env_steps

            for i in range(args.num_envs):
                ep_actions[i].append(actions[i])
                ep_rewards[i].append(float(rewards[i]))
                ep_dones[i].append(float(dones[i]))

                if dones[i]:
                    f_obs = final_obs_list[i]
                    assert f_obs is not None
                    ep_states[i].append(f_obs["state"])
                    ep_proprios[i].append(f_obs["proprio"])
                    ep_poses[i].append(f_obs["pose"])
                    if ep_images is not None:
                        ep_images[i].append(f_obs["image"])

                    # Commit completed episode to Shared-Memory Replay Buffer
                    engine.buffer.add_episode(
                        states=np.asarray(ep_states[i], dtype=np.float32),
                        proprios=np.asarray(ep_proprios[i], dtype=np.float32),
                        actions=np.asarray(ep_actions[i], dtype=np.float32),
                        rewards=np.asarray(ep_rewards[i], dtype=np.float32),
                        dones=np.asarray(ep_dones[i], dtype=np.float32),
                        poses=np.asarray(ep_poses[i], dtype=np.float32),
                        task_id=int(worker_task_ids[i]) if num_tasks > 1 else 0,
                        images=np.asarray(ep_images[i], dtype=np.uint8) if ep_images is not None else None,
                    )

                    recent_ep_returns.append(float(np.sum(ep_rewards[i])))
                    recent_ep_success.append(float(infos[i]["success"]))
                    if len(recent_ep_returns) > 40:
                        recent_ep_returns.pop(0)
                        recent_ep_success.pop(0)

                    # Reset per-env trajectory accumulators with auto-reset obs
                    ep_states[i] = [next_obs["state"][i]]
                    ep_proprios[i] = [next_obs["proprio"][i]]
                    ep_poses[i] = [next_obs["pose"][i]]
                    if ep_images is not None:
                        ep_images[i] = [next_obs["image"][i]]
                    ep_actions[i] = []
                    ep_rewards[i] = []
                    ep_dones[i] = []
                else:
                    ep_states[i].append(next_obs["state"][i])
                    ep_proprios[i].append(next_obs["proprio"][i])
                    ep_poses[i].append(next_obs["pose"][i])
                    if ep_images is not None:
                        ep_images[i].append(next_obs["image"][i])

            if np.any(dones):
                engine.planner.reset(torch.from_numpy(dones))

            obs = next_obs

            # Periodic console progress
            now = time.time()
            if now - last_log_t >= 15.0:
                elapsed = now - t0
                fps = env_steps / max(elapsed, 1e-3)
                gsteps = int(engine.grad_steps_val.value)
                utd = gsteps / max(env_steps, 1)
                mean_r = float(np.mean(recent_ep_returns)) if recent_ep_returns else 0.0
                mean_s = float(np.mean(recent_ep_success)) if recent_ep_success else 0.0
                wm_l = engine.latest_train_metrics.get("wm_loss", 0.0)
                dec_l = engine.latest_train_metrics.get("decoder_loss", 0.0)
                pose_l = engine.latest_train_metrics.get("pose_loss", 0.0)
                print(
                    f"[Step {env_steps:>6d}/{args.total_steps}] FPS={fps:5.1f} | Grad={gsteps:>6d} (UTD={utd:.2f}) "
                    f"| TrainRet={mean_r:6.1f} Succ={mean_s*100:4.1f}% | WM={wm_l:.3f} Dec={dec_l:.4f} Pose={pose_l:.4f}",
                    flush=True,
                )
                last_log_t = now

            # Periodic evaluation (Full MPPI vs Policy-Only) & Checkpointing
            if env_steps >= next_eval_step or env_steps >= args.total_steps:
                engine.pull_latest_weights()
                eval_mppi = evaluate_policy(
                    engine.actor_model,
                    eval_planner,
                    eval_envs,
                    args.obs_mode,
                    engine.actor_device,
                    episodes_per_task=args.eval_episodes,
                    max_steps=args.max_steps,
                    use_mppi=True,
                )
                eval_pi = evaluate_policy(
                    engine.actor_model,
                    eval_planner,
                    eval_envs,
                    args.obs_mode,
                    engine.actor_device,
                    episodes_per_task=args.eval_episodes,
                    max_steps=args.max_steps,
                    use_mppi=False,
                )
                record = {
                    "env_steps": env_steps,
                    "valid_transitions": int(engine.valid_transitions_val.value),
                    "learner_grad_steps": int(engine.grad_steps_val.value),
                    "actor_synced_grad_step": int(engine.synced_grad_step),
                    "grad_steps": int(engine.synced_grad_step),
                    "elapsed_sec": round(time.time() - t0, 1),
                    "train_metrics": engine.latest_train_metrics,
                    **eval_mppi,
                    **eval_pi,
                }
                engine.log_record(record)
                engine.save_checkpoint("latest.pt", extra=record)

                mppi_ret = eval_mppi["mppi/mean_return"]
                mppi_succ = eval_mppi["mppi/mean_success"]
                pi_ret = eval_pi["pi_only/mean_return"]
                pi_succ = eval_pi["pi_only/mean_success"]
                print(
                    f"  >>> [EVAL @ {env_steps}] MPPI: Ret={mppi_ret:6.1f} Succ={mppi_succ*100:4.1f}% | "
                    f"Policy-Only: Ret={pi_ret:6.1f} Succ={pi_succ*100:4.1f}%",
                    flush=True,
                )
                if mppi_ret > best_eval_return:
                    best_eval_return = mppi_ret
                    engine.save_checkpoint("best.pt", extra=record)
                    print(f"  >>> [NEW BEST] Saved best.pt (Return={best_eval_return:.1f})", flush=True)

                next_eval_step += args.eval_every
    finally:
        for e in eval_envs.values():
            e.close()
        vec_env.close()
        engine.shutdown()
        print(f"[ArmDream-MPPI] Finished run '{args.run_name}'. Artifacts in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
