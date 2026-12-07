"""Suboptimal Geometric Heuristic Pusher for Hybrid RL Warm-Start & Benchmark Reference.

Provides a lightweight scripted pusher for all 4 Franka Panda tasks so both
World Model + MPPI and SAC/DrQ-v2 receive identical warm-start episodes in the
Replay Buffer before autonomous online RL takes over and surpasses the heuristic.
"""

from __future__ import annotations

import numpy as np

from .panda_tasks import FrankaPushEnv, TASK_TO_ID
from engine.shm_buffer import SharedReplayBuffer


def heuristic_push_action(env: FrankaPushEnv, noise_std: float = 0.08) -> np.ndarray:
    """Compute a simple geometric pushing action toward the task goal."""
    ee = env.data.site_xpos[env.site_id].copy()
    obj = env.data.xpos[env.obj_body_id].copy()
    goal = env.goal_pos.copy()

    # Determine active target waypoint
    target_xy = goal.copy()
    obj_xy = obj[:2].copy()

    if env.task == "obstacle_push" and env.obstacle_body_id >= 0:
        obs_xy = env.model.body_pos[env.obstacle_body_id, :2].copy()
        same_side = (obj_xy[1] - obs_xy[1]) * (goal[1] - obs_xy[1]) > 0.0
        lane_x = min(obs_xy[0] + 0.145, 0.68)
        if not same_side:
            if obj_xy[0] < lane_x - 0.03:
                # Stage 1: push out into the clear +X bypass lane
                target_xy = np.array([lane_x, obj_xy[1]], dtype=np.float64)
            else:
                # Stage 2: push past the pillar along Y toward goal's half-plane
                target_xy = np.array([lane_x, goal[1]], dtype=np.float64)
        else:
            # Stage 3: already past the pillar — push straight into goal!
            target_xy = goal.copy()

    elif env.task == "clear_push" and env.blocker_body_id >= 0:
        blocker_xy = env.data.xpos[env.blocker_body_id, :2].copy()
        if np.linalg.norm(blocker_xy - goal) < 0.095:
            # First push the blocker away from goal!
            obj_xy = blocker_xy
            away = blocker_xy - goal
            if np.linalg.norm(away) < 1e-4:
                away = np.array([0.0, 1.0])
            target_xy = blocker_xy + 0.16 * (away / (np.linalg.norm(away) + 1e-6))

    # Vector from object to target
    push_dir = target_xy - obj_xy
    dist = float(np.linalg.norm(push_dir))
    if dist < 1e-5:
        return np.zeros(3, dtype=np.float32)
    push_dir = push_dir / dist

    # Desired staging point behind the object
    back_offset = 0.075 if env.task == "slide_shoot" else 0.068
    behind_xy = obj_xy - back_offset * push_dir
    ee_to_behind = behind_xy - ee[:2]
    ee_to_obj = obj_xy - ee[:2]

    # Check if EE is properly positioned behind the object
    dot_align = float(np.dot(ee[:2] - obj_xy, -push_dir))
    lat_err = float(np.linalg.norm((ee[:2] - obj_xy) - dot_align * (-push_dir)))

    if dot_align > 0.025 and lat_err < 0.045:
        # Aligned behind object: drop down and push straight through!
        strike_gain = 1.0 if env.task == "slide_shoot" else 0.85
        des_xy = obj_xy + (0.08 if env.task == "slide_shoot" else 0.04) * push_dir
        des_z = 0.024
        delta_xy = (des_xy - ee[:2]) / (env.delta_scale[:2] + 1e-6) * strike_gain
    else:
        # Need to reposition behind the object; lift slightly if crossing near object
        des_xy = behind_xy
        near_obj = np.linalg.norm(ee_to_obj) < 0.095 and dot_align < 0.02
        des_z = 0.068 if near_obj else 0.030
        delta_xy = ee_to_behind / (env.delta_scale[:2] + 1e-6) * 0.9

    delta_z = (des_z - ee[2]) / (env.delta_scale[2] + 1e-6)
    act = np.array([delta_xy[0], delta_xy[1], delta_z], dtype=np.float32)
    if noise_std > 0.0:
        act = act + np.random.normal(0.0, noise_std, size=3).astype(np.float32)
    return np.clip(act, -1.0, 1.0)


def collect_warmstart_demos(
    buffer: SharedReplayBuffer,
    tasks: list[str],
    episodes_per_task: int,
    obs_mode: str = "vision",
    frame_stack: int = 3,
    camera_name: str = "iso_cam",
    max_steps: int = 120,
    seed: int = 777,
) -> dict[str, float]:
    """Generate warm-start heuristic episodes directly into SharedReplayBuffer."""
    if episodes_per_task <= 0:
        return {"demo_episodes": 0, "demo_steps": 0, "demo_return": 0.0, "demo_success": 0.0}

    multi = len(tasks) > 1
    rets, succs = [], []
    total_steps = 0

    for t_idx, task_name in enumerate(tasks):
        env = FrankaPushEnv(
            task=task_name,
            max_steps=max_steps,
            render_obs=(obs_mode == "vision"),
            frame_stack=frame_stack,
            camera_name=camera_name,
            seed=seed + t_idx * 1000,
        )
        tid = TASK_TO_ID[task_name] if multi else 0
        for ep in range(episodes_per_task):
            obs = env.reset(seed=seed + t_idx * 1000 + ep * 17)
            states = [obs["state"]]
            proprios = [obs["proprio"]]
            poses = [obs["pose"]]
            images = [obs["image"]] if obs_mode == "vision" else None
            actions, rewards, dones = [], [], []
            succ = 0.0
            for _ in range(max_steps):
                act = heuristic_push_action(env, noise_std=0.10)
                obs, r, done, info = env.step(act)
                actions.append(act)
                rewards.append(float(r))
                dones.append(float(done))
                states.append(obs["state"])
                proprios.append(obs["proprio"])
                poses.append(obs["pose"])
                if images is not None:
                    images.append(obs["image"])
                if info["success"] > 0.5:
                    succ = 1.0
                if done:
                    break
            buffer.add_episode(
                states=np.asarray(states, dtype=np.float32),
                proprios=np.asarray(proprios, dtype=np.float32),
                actions=np.asarray(actions, dtype=np.float32),
                rewards=np.asarray(rewards, dtype=np.float32),
                dones=np.asarray(dones, dtype=np.float32),
                poses=np.asarray(poses, dtype=np.float32),
                task_id=tid,
                images=np.asarray(images, dtype=np.uint8) if images is not None else None,
            )
            rets.append(float(np.sum(rewards)))
            succs.append(succ)
            total_steps += len(actions)
        env.close()

    return {
        "demo_episodes": len(rets),
        "demo_steps": total_steps,
        "demo_return": float(np.mean(rets)),
        "demo_success": float(np.mean(succs)),
    }


def collect_teacher_demos(
    buffer: SharedReplayBuffer,
    teacher_ckpt: str,
    tasks: list[str],
    episodes_per_task: int,
    obs_mode: str = "vision",
    frame_stack: int = 1,
    camera_name: str = "iso_cam",
    max_steps: int = 120,
    seed: int = 888,
) -> dict[str, float]:
    """Roll out a trained State-Based World Model Teacher to seed Vision Student buffer."""
    import torch
    from world_model.model import WorldModel, WorldModelConfig
    from world_model.mppi import MPPIConfig, MPPIPlanner

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    wm_cfg = WorldModelConfig(**data["wm_cfg"])
    mppi_cfg = MPPIConfig(**data.get("mppi_cfg", {}))
    teacher = WorldModel(wm_cfg).to(device)
    teacher.load_state_dict(data["model_state_dict"], strict=True)
    teacher.eval()
    planner = MPPIPlanner(mppi_cfg, action_dim=wm_cfg.action_dim, device=device)

    multi = len(tasks) > 1
    rets, succs = [], []
    total_steps = 0

    for t_idx, task_name in enumerate(tasks):
        env = FrankaPushEnv(
            task=task_name,
            max_steps=max_steps,
            render_obs=(obs_mode == "vision"),
            frame_stack=frame_stack,
            camera_name=camera_name,
            seed=seed + t_idx * 1000,
        )
        tid = TASK_TO_ID[task_name] if multi else 0
        t_tensor = torch.tensor([tid], dtype=torch.long, device=device) if wm_cfg.num_tasks > 1 else None

        for ep in range(episodes_per_task):
            obs = env.reset(seed=seed + t_idx * 1000 + ep * 19)
            planner.reset()
            states = [obs["state"]]
            proprios = [obs["proprio"]]
            poses = [obs["pose"]]
            images = [obs["image"]] if obs_mode == "vision" else None
            actions, rewards, dones = [], [], []
            succ = 0.0
            with torch.no_grad():
                for _ in range(max_steps):
                    st = torch.from_numpy(obs["state"]).unsqueeze(0).to(device)
                    z = teacher.encode(obs_state=st, task=t_tensor)
                    act_t, _ = planner.plan(teacher, z, task=t_tensor, eval_mode=True)
                    act = act_t.squeeze(0).cpu().numpy()
                    # Mild exploration noise on half the episodes for wider state coverage
                    if ep % 2 == 1:
                        act = np.clip(act + np.random.normal(0.0, 0.06, size=act.shape), -1.0, 1.0).astype(np.float32)
                    obs, r, done, info = env.step(act)
                    actions.append(act)
                    rewards.append(float(r))
                    dones.append(float(done))
                    states.append(obs["state"])
                    proprios.append(obs["proprio"])
                    poses.append(obs["pose"])
                    if images is not None:
                        images.append(obs["image"])
                    if info["success"] > 0.5:
                        succ = 1.0
                    if done:
                        break
            buffer.add_episode(
                states=np.asarray(states, dtype=np.float32),
                proprios=np.asarray(proprios, dtype=np.float32),
                actions=np.asarray(actions, dtype=np.float32),
                rewards=np.asarray(rewards, dtype=np.float32),
                dones=np.asarray(dones, dtype=np.float32),
                poses=np.asarray(poses, dtype=np.float32),
                task_id=tid,
                images=np.asarray(images, dtype=np.uint8) if images is not None else None,
            )
            rets.append(float(np.sum(rewards)))
            succs.append(succ)
            total_steps += len(actions)
        env.close()

    return {
        "demo_episodes": len(rets),
        "demo_steps": total_steps,
        "demo_return": float(np.mean(rets)),
        "demo_success": float(np.mean(succs)),
    }
