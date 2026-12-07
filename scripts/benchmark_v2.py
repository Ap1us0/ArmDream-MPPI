"""Rigorous 20-Seed Quantitative & Zero-Shot Test-Time Replanning Benchmark (v2).

Evaluates:
  1. Standard Push-T 3D (20 fixed seeds, mean +/- std):
     - Heuristic Demo Script (warm-start reference)
     - SAC / DrQ-v2 (3-frame + 50 demos)
     - v2 World Model: Policy-Only vs MPPI (H=1) vs MPPI (H=5)
     - Ablations: Joint-Grad Decoder & 1-Frame RGB
  2. Zero-Shot Test-Time Replanning (20 fixed seeds, NO retraining):
     - Virtual keep-out zone placed on the path + shifted test-time goal
     - Compares Obstacle Violation Rate (%) & Custom Goal Error (cm)
       for WM+MPPI (Zero-Shot) vs Policy-Only vs SAC.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.demo_script import heuristic_push_action
from envs.panda_tasks import FrankaPushEnv, TASK_TO_ID
from engine.baselines.sac import SACAgent, SACConfig
from world_model.model import WorldModel, WorldModelConfig
from world_model.mppi import MPPIConfig, MPPIPlanner


def load_wm(ckpt_path: Path, device: torch.device, horizon_override: int | None = None):
    data = torch.load(ckpt_path, map_location=device, weights_only=False)
    wm_cfg = WorldModelConfig(**data["wm_cfg"])
    mppi_dict = dict(data.get("mppi_cfg", {}))
    if horizon_override is not None:
        mppi_dict["horizon"] = horizon_override
    mppi_cfg = MPPIConfig(**mppi_dict)
    model = WorldModel(wm_cfg).to(device)
    model.load_state_dict(data["model_state_dict"], strict=True)
    model.eval()
    planner = MPPIPlanner(mppi_cfg, action_dim=wm_cfg.action_dim, device=device)
    return model, planner, wm_cfg


def load_sac(ckpt_path: Path, device: torch.device):
    data = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = SACConfig(**data["cfg"])
    agent = SACAgent(cfg, device=device)
    agent.load_state_dict(data["state_dict"], strict=True)
    agent.eval()
    return agent, cfg


@torch.no_grad()
def eval_standard_20(
    name: str,
    kind: str,  # "heuristic", "wm_mppi", "wm_pi", "sac"
    task: str = "push_t",
    ckpt_path: Path | None = None,
    horizon_override: int | None = None,
    num_seeds: int = 20,
    max_steps: int = 120,
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, float]:
    frame_stack = 3
    model = planner = sac = None
    obs_mode = "vision"

    if kind in ("wm_mppi", "wm_pi"):
        assert ckpt_path is not None
        model, planner, wm_cfg = load_wm(ckpt_path, device, horizon_override=horizon_override)
        frame_stack = max(1, wm_cfg.image_channels // 3)
        obs_mode = wm_cfg.obs_mode
    elif kind == "sac":
        assert ckpt_path is not None
        sac, sac_cfg = load_sac(ckpt_path, device)
        frame_stack = max(1, sac_cfg.image_channels // 3)
        obs_mode = sac_cfg.obs_mode

    env = FrankaPushEnv(
        task=task,
        max_steps=max_steps,
        render_obs=(obs_mode == "vision" and kind != "heuristic"),
        frame_stack=frame_stack,
        seed=2000,
    )

    rets, succs, final_dists = [], [], []
    tid = TASK_TO_ID[task] if (model is not None and model.cfg.num_tasks > 1) else 0
    task_t = torch.tensor([tid], dtype=torch.long, device=device) if (model is not None and model.cfg.num_tasks > 1) else None

    for s in range(num_seeds):
        obs = env.reset(seed=2000 + s * 37)
        if planner is not None:
            planner.reset()
        ep_ret, succ = 0.0, 0.0
        last_dist = 0.0
        for _ in range(max_steps):
            if kind == "heuristic":
                act = heuristic_push_action(env, noise_std=0.0)
            elif kind == "sac":
                assert sac is not None
                img = torch.from_numpy(obs["image"]).unsqueeze(0).to(device)
                prop = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
                act = sac.act(obs_image=img, obs_proprio=prop, deterministic=True).squeeze(0).cpu().numpy()
            else:
                assert model is not None and planner is not None
                img = torch.from_numpy(obs["image"]).unsqueeze(0).to(device)
                prop = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
                z = model.encode(obs_image=img, obs_proprio=prop, task=task_t, augment=False)
                if kind == "wm_mppi":
                    act_t, _ = planner.plan(model, z, task=task_t, eval_mode=True)
                else:
                    act_t, _, _ = model.pi(z, task=task_t, deterministic=True)
                act = act_t.squeeze(0).cpu().numpy()

            obs, r, done, info = env.step(act)
            ep_ret += r
            last_dist = info["dist_obj_goal"]
            if info["success"] > 0.5:
                succ = 1.0
            if done:
                break
        rets.append(ep_ret)
        succs.append(succ)
        final_dists.append(last_dist * 100.0)  # cm

    env.close()
    res = {
        "name": name,
        "return_mean": float(np.mean(rets)),
        "return_std": float(np.std(rets)),
        "success_pct": float(np.mean(succs) * 100.0),
        "final_dist_cm": float(np.mean(final_dists)),
    }
    print(
        f"  [Std-20] {name:30s} | Ret={res['return_mean']:6.1f} +/- {res['return_std']:4.1f} "
        f"| Succ={res['success_pct']:5.1f}% | FinalDist={res['final_dist_cm']:4.1f} cm",
        flush=True,
    )
    return res


@torch.no_grad()
def eval_zeroshot_replanning(
    name: str,
    kind: str,  # "wm_mppi_zs", "wm_pi", "sac"
    ckpt_path: Path,
    num_seeds: int = 20,
    max_steps: int = 100,
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, float]:
    """Zero-shot virtual keep-out obstacle + shifted custom goal benchmark (NO retraining)."""
    model = planner = sac = None
    if kind in ("wm_mppi_zs", "wm_pi"):
        model, planner, wm_cfg = load_wm(ckpt_path, device)
        frame_stack = max(1, wm_cfg.image_channels // 3)
    else:
        sac, sac_cfg = load_sac(ckpt_path, device)
        frame_stack = max(1, sac_cfg.image_channels // 3)

    env = FrankaPushEnv(task="push_t", max_steps=max_steps, render_obs=True, frame_stack=frame_stack, seed=5000)

    viol_rates, min_clears, goal_dists = [], [], []
    obs_rad = 0.085

    for s in range(num_seeds):
        obs = env.reset(seed=5000 + s * 41)
        if planner is not None:
            planner.reset()

        # Place virtual keep-out zone directly between initial object and shifted test-time goal
        obj_start = env.data.xpos[env.obj_body_id, :2].copy()
        new_goal = np.array([0.56, 0.12 if obj_start[1] < 0 else -0.12], dtype=np.float64)
        refreshed = env.set_goal(float(new_goal[0]), float(new_goal[1]), 0.0, refresh_obs=True)
        if refreshed is not None:
            obs = refreshed
        vobs_xy = 0.5 * (obj_start + new_goal)

        vobs_tuple = (float(vobs_xy[0]), float(vobs_xy[1]), obs_rad, 12.0) if kind == "wm_mppi_zs" else None
        cgoal_tuple = (float(new_goal[0]), float(new_goal[1]), 3.5) if kind == "wm_mppi_zs" else None

        violated = 0.0
        min_d_obs = 999.0
        min_d_goal = 999.0

        for _ in range(max_steps):
            if kind == "sac":
                assert sac is not None
                img = torch.from_numpy(obs["image"]).unsqueeze(0).to(device)
                prop = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
                act = sac.act(obs_image=img, obs_proprio=prop, deterministic=True).squeeze(0).cpu().numpy()
            else:
                assert model is not None and planner is not None
                img = torch.from_numpy(obs["image"]).unsqueeze(0).to(device)
                prop = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
                z = model.encode(obs_image=img, obs_proprio=prop, augment=False)
                if kind == "wm_mppi_zs":
                    act_t, _ = planner.plan(
                        model, z, eval_mode=True, virtual_obstacle=vobs_tuple, custom_goal=cgoal_tuple
                    )
                else:
                    act_t, _, _ = model.pi(z, deterministic=True)
                act = act_t.squeeze(0).cpu().numpy()

            obs, r, done, info = env.step(act)
            obj_xy = info["obj_xy"]
            d_obs = float(np.linalg.norm(obj_xy - vobs_xy))
            d_goal = float(np.linalg.norm(obj_xy - new_goal))
            if d_obs < obs_rad:
                violated = 1.0
            min_d_obs = min(min_d_obs, d_obs)
            min_d_goal = min(min_d_goal, d_goal)
            if done:
                break

        viol_rates.append(violated * 100.0)
        min_clears.append(min_d_obs * 100.0)
        goal_dists.append(min_d_goal * 100.0)

    env.close()
    res = {
        "name": name,
        "violation_pct": float(np.mean(viol_rates)),
        "min_clearance_cm": float(np.mean(min_clears)),
        "best_goal_dist_cm": float(np.mean(goal_dists)),
    }
    print(
        f"  [ZeroShot-20] {name:26s} | ObsViolation={res['violation_pct']:5.1f}% "
        f"| MinClear={res['min_clearance_cm']:4.1f} cm | BestGoalDist={res['best_goal_dist_cm']:4.1f} cm",
        flush=True,
    )
    return res


def plot_v2_summary(std_rows: list[dict], zs_rows: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=130)

    names = [r["name"] for r in std_rows]
    rets = [r["return_mean"] for r in std_rows]
    stds = [r["return_std"] for r in std_rows]
    colors = ["#64748b", "#16a34a", "#f59e0b", "#60a5fa", "#2563eb", "#ef4444", "#a855f7"][: len(names)]
    x = np.arange(len(names))
    bars = ax1.bar(x, rets, yerr=stds, capsize=4, color=colors, alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("Mean Return (20 Fixed Seeds)")
    ax1.set_title("v2 Standard Push-T 3D Benchmark & Ablations")
    ax1.grid(axis="y", alpha=0.3)
    for b, r in zip(bars, std_rows):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 4, f"{r['success_pct']:.0f}%", ha="center", fontsize=8, fontweight="bold")

    if zs_rows:
        znames = [r["name"] for r in zs_rows]
        viols = [r["violation_pct"] for r in zs_rows]
        gdists = [r["best_goal_dist_cm"] for r in zs_rows]
        xz = np.arange(len(znames))
        w = 0.35
        ax2.bar(xz - w / 2, viols, width=w, label="Virtual Obs Violation (%)", color="#ef4444", alpha=0.85)
        ax2.bar(xz + w / 2, gdists, width=w, label="Best Goal Dist (cm)", color="#2563eb", alpha=0.85)
        ax2.set_xticks(xz)
        ax2.set_xticklabels(znames, rotation=15, ha="right", fontsize=9)
        ax2.set_ylabel("Lower is Better")
        ax2.set_title("Zero-Shot Test-Time Replanning (No Retraining)")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved v2 benchmark chart -> {out_path}", flush=True)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    runs = ROOT / "runs"

    std_rows: list[dict] = []
    std_rows.append(eval_standard_20("Heuristic Demos", "heuristic", device=device))

    sac_ckpt = runs / "v2_sac_push_t" / "best.pt"
    if sac_ckpt.exists():
        std_rows.append(eval_standard_20("SAC/DrQ-v2 (3f+Demos)", "sac", ckpt_path=sac_ckpt, device=device))

    wm_ckpt = runs / "v2_wm_push_t" / "best.pt"
    if wm_ckpt.exists():
        std_rows.append(eval_standard_20("WM Policy-Only", "wm_pi", ckpt_path=wm_ckpt, device=device))
        std_rows.append(eval_standard_20("WM + MPPI (H=1)", "wm_mppi", ckpt_path=wm_ckpt, horizon_override=1, device=device))
        std_rows.append(eval_standard_20("WM + MPPI (H=5, Full)", "wm_mppi", ckpt_path=wm_ckpt, horizon_override=5, device=device))

    jdec_ckpt = runs / "v2_ablation_joint_dec" / "best.pt"
    if jdec_ckpt.exists():
        std_rows.append(eval_standard_20("Ablation: Joint-Grad Dec", "wm_mppi", ckpt_path=jdec_ckpt, horizon_override=5, device=device))

    f1_ckpt = runs / "v2_ablation_1frame" / "best.pt"
    if f1_ckpt.exists():
        std_rows.append(eval_standard_20("Ablation: 1-Frame RGB", "wm_mppi", ckpt_path=f1_ckpt, horizon_override=5, device=device))

    zs_rows: list[dict] = []
    if wm_ckpt.exists():
        zs_rows.append(eval_zeroshot_replanning("WM + MPPI (Zero-Shot)", "wm_mppi_zs", wm_ckpt, device=device))
        zs_rows.append(eval_zeroshot_replanning("WM Policy-Only", "wm_pi", wm_ckpt, device=device))
    if sac_ckpt.exists():
        zs_rows.append(eval_zeroshot_replanning("SAC/DrQ-v2", "sac", sac_ckpt, device=device))

    out_json = runs / "v2_benchmark_results.json"
    out_json.write_text(json.dumps({"standard_20": std_rows, "zeroshot_20": zs_rows}, indent=2), encoding="utf-8")
    plot_v2_summary(std_rows, zs_rows, ROOT / "assets" / "v2_benchmark_summary.png")


if __name__ == "__main__":
    main()
