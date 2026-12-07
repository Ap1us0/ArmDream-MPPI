"""Paired-Seed MPPI Attribution, Per-Horizon Rollout Error, & Zero-Shot Safe-Arrival Diagnosis.

Runs on a single trained checkpoint (default: runs/v3_studio_vision_push_t/best.pt)
with isolated deterministic MPPI RNG per seed so every variant is compared on the
EXACT same 20 unseen seeds (paired differences).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.panda_tasks import FrankaPushEnv
from world_model.model import WorldModel, WorldModelConfig
from world_model.mppi import MPPIConfig, MPPIPlanner


def _angle_diff_deg(cos_p: float, sin_p: float, cos_t: float, sin_t: float) -> float:
    ap = math.atan2(sin_p, cos_p)
    at = math.atan2(sin_t, cos_t)
    diff = (ap - at + math.pi) % (2.0 * math.pi) - math.pi
    return abs(math.degrees(diff))


@torch.no_grad()
def run_paired_attribution(
    model: WorldModel,
    wm_cfg: WorldModelConfig,
    device: torch.device,
    task: str = "push_t",
    num_seeds: int = 20,
    max_steps: int = 120,
) -> list[dict]:
    frame_stack = max(1, wm_cfg.image_channels // 3)
    obs_cam = getattr(wm_cfg, "camera_name", "iso_cam")
    env = FrankaPushEnv(
        task=task,
        max_steps=max_steps,
        render_obs=(wm_cfg.obs_mode == "vision"),
        frame_stack=frame_stack,
        camera_name=obs_cam,
        seed=3000,
    )

    variants = [
        ("Policy-Only", None),
        ("MPPI H=1", MPPIConfig(horizon=1, num_samples=256, iterations=6, smoothness_coef=0.08, use_terminal_q=True)),
        ("MPPI H=3", MPPIConfig(horizon=3, num_samples=256, iterations=6, smoothness_coef=0.08, use_terminal_q=True)),
        ("MPPI H=5 (Full)", MPPIConfig(horizon=5, num_samples=256, iterations=6, smoothness_coef=0.08, use_terminal_q=True)),
        ("MPPI H=5 (No Term-Q)", MPPIConfig(horizon=5, num_samples=256, iterations=6, smoothness_coef=0.08, use_terminal_q=False)),
        ("MPPI H=5 (No Smooth)", MPPIConfig(horizon=5, num_samples=256, iterations=6, smoothness_coef=0.0, use_terminal_q=True)),
    ]

    seeds = [3000 + i * 43 for i in range(num_seeds)]
    per_var_rets: dict[str, np.ndarray] = {}
    rows: list[dict] = []

    print(f"\n=== 1. Paired-Seed MPPI Attribution ({num_seeds} Fixed Unseen Seeds) ===", flush=True)
    for name, mcfg in variants:
        planner = MPPIPlanner(mcfg, action_dim=wm_cfg.action_dim, device=device) if mcfg is not None else None
        rets, succs, dists, yaws, lat_ms = [], [], [], [], []

        for s in seeds:
            obs = env.reset(seed=s)
            if planner is not None:
                planner.reset()
            gen = torch.Generator(device=device).manual_seed(s + 9999)
            ep_ret = 0.0
            succ = 0.0
            last_info = {"dist_obj_goal": 0.0, "yaw_err": 0.0}

            for _ in range(max_steps):
                if wm_cfg.obs_mode == "vision":
                    img = torch.from_numpy(obs["image"]).unsqueeze(0).to(device)
                    prop = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
                    z = model.encode(obs_image=img, obs_proprio=prop, augment=False)
                else:
                    st = torch.from_numpy(obs["state"]).unsqueeze(0).to(device)
                    z = model.encode(obs_state=st)

                t0 = time.perf_counter()
                if planner is not None:
                    act_t, _ = planner.plan(model, z, eval_mode=True, generator=gen)
                else:
                    act_t, _, _ = model.pi(z, deterministic=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

                obs, r, done, last_info = env.step(act_t.squeeze(0).cpu().numpy())
                ep_ret += r
                if last_info["success"] > 0.5:
                    succ = 1.0
                if done:
                    break

            rets.append(ep_ret)
            succs.append(succ)
            dists.append(last_info["dist_obj_goal"] * 100.0)
            yaws.append(math.degrees(last_info["yaw_err"]))

        arr = np.asarray(rets, dtype=np.float64)
        per_var_rets[name] = arr
        delta = arr - per_var_rets["Policy-Only"]
        per_seed = [
            {
                "seed": int(seeds[idx]),
                "return": round(float(rets[idx]), 2),
                "delta_vs_pi": round(float(delta[idx]), 2),
                "success": bool(succs[idx] > 0.5),
                "final_dist_cm": round(float(dists[idx]), 2),
                "final_yaw_deg": round(float(yaws[idx]), 1),
            }
            for idx in range(num_seeds)
        ]
        row = {
            "name": name,
            "return_mean": float(np.mean(arr)),
            "return_std": float(np.std(arr)),
            "paired_delta_mean": float(np.mean(delta)),
            "paired_delta_std": float(np.std(delta)),
            "success_pct": float(np.mean(succs) * 100.0),
            "final_dist_cm": float(np.mean(dists)),
            "final_yaw_deg": float(np.mean(yaws)),
            "plan_ms": float(np.mean(lat_ms)),
            "per_seed": per_seed,
        }
        rows.append(row)
        print(
            f"  {name:22s} | Ret={row['return_mean']:6.1f} +/- {row['return_std']:5.1f} "
            f"| dRet={row['paired_delta_mean']:+6.1f} | Succ={row['success_pct']:5.1f}% "
            f"| Dist={row['final_dist_cm']:4.1f}cm | Yaw={row['final_yaw_deg']:4.1f}deg | {row['plan_ms']:4.1f}ms",
            flush=True,
        )

    env.close()
    return rows


@torch.no_grad()
def run_horizon_error_diagnosis(
    model: WorldModel,
    wm_cfg: WorldModelConfig,
    device: torch.device,
    task: str = "push_t",
    horizon: int = 5,
    num_eps: int = 8,
    max_steps: int = 80,
) -> list[dict]:
    """Measure open-loop multi-step prediction error for h = 1..horizon."""
    frame_stack = max(1, wm_cfg.image_channels // 3)
    obs_cam = getattr(wm_cfg, "camera_name", "iso_cam")
    env = FrankaPushEnv(
        task=task,
        max_steps=max_steps,
        render_obs=(wm_cfg.obs_mode == "vision"),
        frame_stack=frame_stack,
        camera_name=obs_cam,
        seed=4000,
    )
    xy_errs = {h: [] for h in range(1, horizon + 1)}
    yaw_errs = {h: [] for h in range(1, horizon + 1)}
    rew_errs = {h: [] for h in range(1, horizon + 1)}
    z_drifts = {h: [] for h in range(1, horizon + 1)}

    for ep in range(num_eps):
        obs = env.reset(seed=4000 + ep * 29)
        zs, acts, rews, poses = [], [], [], []
        for _ in range(max_steps):
            if wm_cfg.obs_mode == "vision":
                z = model.encode(
                    obs_image=torch.from_numpy(obs["image"]).unsqueeze(0).to(device),
                    obs_proprio=torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device),
                    augment=False,
                )
            else:
                z = model.encode(obs_state=torch.from_numpy(obs["state"]).unsqueeze(0).to(device))
            a_t, _, _ = model.pi(z, deterministic=False)
            act = a_t.squeeze(0).cpu().numpy()
            zs.append(z)
            poses.append(obs["pose"].copy())
            obs, r, done, _ = env.step(act)
            acts.append(a_t)
            rews.append(float(r))
            if done:
                break
        # Final state
        if wm_cfg.obs_mode == "vision":
            z_end = model.encode(
                obs_image=torch.from_numpy(obs["image"]).unsqueeze(0).to(device),
                obs_proprio=torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device),
                augment=False,
            )
        else:
            z_end = model.encode(obs_state=torch.from_numpy(obs["state"]).unsqueeze(0).to(device))
        zs.append(z_end)
        poses.append(obs["pose"].copy())

        # Evaluate open-loop rollouts from every start t
        for t in range(len(acts) - horizon):
            z_hat = zs[t]
            for h in range(1, horizon + 1):
                r_hat = float(model.reward(z_hat, acts[t + h - 1]).item())
                z_hat = model.next_latent(z_hat, acts[t + h - 1])
                rew_errs[h].append(abs(r_hat - rews[t + h - 1]))
                z_drifts[h].append(float(torch.norm(z_hat - zs[t + h], dim=-1).item()))
                if model.pose_probe is not None:
                    p_hat = model.predict_pose(z_hat, detach=True).squeeze(0).cpu().numpy()
                    p_gt = poses[t + h]
                    xy_errs[h].append(float(np.linalg.norm(p_hat[:2] - p_gt[:2])) * 100.0)
                    yaw_errs[h].append(_angle_diff_deg(p_hat[2], p_hat[3], p_gt[2], p_gt[3]))

    env.close()
    print(f"\n=== 2. Open-Loop Multi-Step Prediction Error (h=1..{horizon}) ===", flush=True)
    rows = []
    for h in range(1, horizon + 1):
        row = {
            "h": h,
            "xy_err_cm": float(np.mean(xy_errs[h])) if xy_errs[h] else 0.0,
            "yaw_err_deg": float(np.mean(yaw_errs[h])) if yaw_errs[h] else 0.0,
            "rew_mae": float(np.mean(rew_errs[h])),
            "latent_l2": float(np.mean(z_drifts[h])),
        }
        rows.append(row)
        print(
            f"  h={h} | ObjXY_Err={row['xy_err_cm']:4.2f} cm | ObjYaw_Err={row['yaw_err_deg']:5.1f} deg "
            f"| Reward_MAE={row['rew_mae']:.3f} | Latent_L2={row['latent_l2']:.4f}",
            flush=True,
        )
    return rows


@torch.no_grad()
def run_zeroshot_safe_arrival(
    model: WorldModel,
    wm_cfg: WorldModelConfig,
    device: torch.device,
    task: str = "push_t",
    num_seeds: int = 20,
    max_steps: int = 100,
) -> list[dict]:
    """Zero-Shot Virtual Obstacle + Shifted Goal with Safe-Arrival Rate (reached < 8cm AND 0 violation)."""
    frame_stack = max(1, wm_cfg.image_channels // 3)
    obs_cam = getattr(wm_cfg, "camera_name", "iso_cam")
    env = FrankaPushEnv(
        task=task,
        max_steps=max_steps,
        render_obs=(wm_cfg.obs_mode == "vision"),
        frame_stack=frame_stack,
        camera_name=obs_cam,
        seed=5000,
    )
    obs_rad = 0.085
    arrive_thresh = 0.080  # 8 cm

    print(f"\n=== 3. Zero-Shot Safe-Arrival Benchmark ({num_seeds} Fixed Seeds, Atomic set_goal) ===", flush=True)
    rows = []
    for name, use_mppi in [("WM + MPPI (Zero-Shot)", True), ("WM Policy-Only", False)]:
        planner = MPPIPlanner(MPPIConfig(horizon=5, num_samples=256, iterations=6), wm_cfg.action_dim, device) if use_mppi else None
        viols, safe_arrivals, best_gdists, min_clears = [], [], [], []

        for i in range(num_seeds):
            s = 5000 + i * 41
            obs = env.reset(seed=s)
            if planner is not None:
                planner.reset()
            gen = torch.Generator(device=device).manual_seed(s + 777)

            obj_start = env.data.xpos[env.obj_body_id, :2].copy()
            new_goal = np.array([0.56, 0.12 if obj_start[1] < 0 else -0.12], dtype=np.float64)
            # Atomic set_goal: resets progress baseline & refreshes obs!
            refreshed = env.set_goal(float(new_goal[0]), float(new_goal[1]), 0.0, refresh_obs=True)
            if refreshed is not None:
                obs = refreshed
            vobs_xy = 0.5 * (obj_start + new_goal)

            vobs_tuple = (float(vobs_xy[0]), float(vobs_xy[1]), obs_rad, 12.0) if use_mppi else None
            cgoal_tuple = (float(new_goal[0]), float(new_goal[1]), 3.5) if use_mppi else None

            violated = False
            arrived = False
            min_d_obs = 999.0
            min_d_goal = 999.0

            for _ in range(max_steps):
                if wm_cfg.obs_mode == "vision":
                    z = model.encode(
                        obs_image=torch.from_numpy(obs["image"]).unsqueeze(0).to(device),
                        obs_proprio=torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device),
                        augment=False,
                    )
                else:
                    z = model.encode(obs_state=torch.from_numpy(obs["state"]).unsqueeze(0).to(device))

                if planner is not None:
                    act_t, _ = planner.plan(
                        model, z, eval_mode=True, virtual_obstacle=vobs_tuple, custom_goal=cgoal_tuple, generator=gen
                    )
                else:
                    act_t, _, _ = model.pi(z, deterministic=True)

                obs, r, done, info = env.step(act_t.squeeze(0).cpu().numpy())
                obj_xy = info["obj_xy"]
                d_obs = float(np.linalg.norm(obj_xy - vobs_xy))
                d_goal = float(np.linalg.norm(obj_xy - new_goal))
                if d_obs < obs_rad:
                    violated = True
                if d_goal < arrive_thresh:
                    arrived = True
                min_d_obs = min(min_d_obs, d_obs)
                min_d_goal = min(min_d_goal, d_goal)
                if done:
                    break

            viols.append(100.0 if violated else 0.0)
            safe_arrivals.append(100.0 if (arrived and not violated) else 0.0)
            best_gdists.append(min_d_goal * 100.0)
            min_clears.append(min_d_obs * 100.0)

        row = {
            "name": name,
            "violation_pct": float(np.mean(viols)),
            "safe_arrival_pct": float(np.mean(safe_arrivals)),
            "min_clearance_cm": float(np.mean(min_clears)),
            "best_goal_dist_cm": float(np.mean(best_gdists)),
        }
        rows.append(row)
        print(
            f"  {name:24s} | Violation={row['violation_pct']:5.1f}% | SafeArrival={row['safe_arrival_pct']:5.1f}% "
            f"| MinClear={row['min_clearance_cm']:4.1f}cm | BestGoalDist={row['best_goal_dist_cm']:4.1f}cm",
            flush=True,
        )

    env.close()
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="runs/v3_studio_vision_push_t/best.pt")
    p.add_argument("--task", type=str, default="push_t")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--out", type=str, default="runs/mppi_diagnosis_v3.json")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = ROOT / args.ckpt
    data = torch.load(ckpt_path, map_location=device, weights_only=False)
    wm_cfg = WorldModelConfig(**data["wm_cfg"])
    model = WorldModel(wm_cfg).to(device)
    model.load_state_dict(data["model_state_dict"], strict=True)
    model.eval()
    print(f"Loaded {args.ckpt} | task={args.task} | mode={wm_cfg.obs_mode} | env_steps={data.get('env_steps')} | device={device}", flush=True)

    attr = run_paired_attribution(model, wm_cfg, device, task=args.task, num_seeds=args.seeds)
    herr = run_horizon_error_diagnosis(model, wm_cfg, device, task=args.task, horizon=5)
    zs = run_zeroshot_safe_arrival(model, wm_cfg, device, task=args.task, num_seeds=args.seeds)

    out = ROOT / args.out
    out.write_text(json.dumps({"ckpt": args.ckpt, "task": args.task, "attribution": attr, "horizon_error": herr, "zeroshot": zs}, indent=2), encoding="utf-8")
    print(f"\nSaved full diagnostic report -> {out}", flush=True)


if __name__ == "__main__":
    main()
