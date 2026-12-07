"""Evaluation, Real-vs-Dream Video Generator, and Training Curve Plotter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from envs.panda_tasks import FrankaPushEnv, TASK_TO_ID
from ui.app import draw_tactical_map, make_dream_strip
from world_model.model import WorldModel, WorldModelConfig
from world_model.mppi import MPPIConfig, MPPIPlanner


def plot_runs(run_dirs: list[Path], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    for rdir in run_dirs:
        mfile = rdir / "metrics.jsonl"
        if not mfile.exists():
            continue
        rows = [json.loads(line) for line in mfile.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        steps = [r["env_steps"] for r in rows]
        if "mppi/mean_return" in rows[0]:
            ax1.plot(steps, [r["mppi/mean_return"] for r in rows], marker="o", label=f"{rdir.name} (WM+MPPI)")
            ax1.plot(steps, [r["pi_only/mean_return"] for r in rows], ls="--", alpha=0.75, label=f"{rdir.name} (Policy-Only)")
            ax2.plot(steps, [r["mppi/mean_success"] * 100 for r in rows], marker="o", label=f"{rdir.name} (WM+MPPI)")
            ax2.plot(steps, [r["pi_only/mean_success"] * 100 for r in rows], ls="--", alpha=0.75, label=f"{rdir.name} (Policy-Only)")
        elif "sac/mean_return" in rows[0]:
            ax1.plot(steps, [r["sac/mean_return"] for r in rows], marker="s", label=f"{rdir.name} (SAC Baseline)")
            ax2.plot(steps, [r["sac/mean_success"] * 100 for r in rows], marker="s", label=f"{rdir.name} (SAC Baseline)")

    ax1.set_title("Evaluation Return vs Environment Steps")
    ax1.set_xlabel("Env Steps")
    ax1.set_ylabel("Mean Return")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Success Rate (%) vs Environment Steps")
    ax2.set_xlabel("Env Steps")
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_ylim(-5, 105)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved comparison plot -> {out_path}")


@torch.no_grad()
def record_dream_gif(
    ckpt_path: Path,
    task: str,
    out_gif: Path,
    max_steps: int = 120,
    seed: int = 7,
    horizon_override: int | None = None,
    disturb_at: int | None = None,
    fps: int = 6,
) -> dict[str, float]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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
    gen = torch.Generator(device=device).manual_seed(seed + 9999)

    frame_stack = max(1, wm_cfg.image_channels // 3)
    obs_cam = getattr(wm_cfg, "camera_name", "iso_cam")
    env = FrankaPushEnv(
        task=task,
        max_steps=max_steps,
        render_obs=(wm_cfg.obs_mode == "vision"),
        frame_stack=frame_stack,
        camera_name=obs_cam,
        seed=seed,
    )
    obs = env.reset(seed=seed)
    tid = TASK_TO_ID[task] if wm_cfg.num_tasks > 1 else 0
    task_t = torch.tensor([tid], dtype=torch.long, device=device) if wm_cfg.num_tasks > 1 else None

    frames = []
    total_ret = 0.0
    succ = 0.0

    for step in range(max_steps):
        if disturb_at is not None and step == disturb_at:
            env.apply_disturbance()

        if wm_cfg.obs_mode == "vision":
            img_t = torch.from_numpy(obs["image"]).unsqueeze(0).to(device)
            prop_t = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
            z = model.encode(obs_image=img_t, obs_proprio=prop_t, task=task_t, augment=False)
        else:
            st_t = torch.from_numpy(obs["state"]).unsqueeze(0).to(device)
            z = model.encode(obs_state=st_t, task=task_t)

        act_t, diag = planner.plan(model, z, task=task_t, eval_mode=True, return_diagnostics=True, generator=gen)
        obs, r, done, info = env.step(act_t.squeeze(0).cpu().numpy())
        total_ret += r
        if info["success"] > 0.5:
            succ = 1.0

        if step % 2 == 0:
            real_rgb = env.render_rgb(width=320, height=260, camera="iso_cam")
            poses = diag["poses"][0].cpu().numpy() if "poses" in diag else None
            tac = draw_tactical_map(info["obj_xy"], info["goal_xy"], info["ee_xyz"], poses, size=260)
            top_row = np.concatenate([real_rgb, tac], axis=1)  # [260, 580, 3]
            if "dream_frames" in diag:
                strip = make_dream_strip(obs.get("image"), diag["dream_frames"][0].cpu().numpy())
                # Resize strip width to match top_row width (580)
                from PIL import Image
                strip_im = Image.fromarray(strip).resize((top_row.shape[1], int(strip.shape[0] * top_row.shape[1] / strip.shape[1])))
                combined = np.concatenate([top_row, np.asarray(strip_im)], axis=0)
            else:
                combined = top_row
            frames.append(combined)

        if done:
            break

    env.close()
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_gif, frames, fps=fps, loop=0)
    print(f"Saved Real-vs-Dream GIF -> {out_gif} | Return={total_ret:.1f} | Success={succ} | FPS={fps}")
    return {"return": total_ret, "success": succ}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot-runs", nargs="*", default=[])
    p.add_argument("--plot-out", type=str, default="assets/comparison.png")
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--task", type=str, default="push_t")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--gif-out", type=str, default="assets/dream_demo.gif")
    p.add_argument("--disturb-at", type=int, default=-1)
    args = p.parse_args()

    if args.plot_runs:
        plot_runs([Path(r) for r in args.plot_runs], Path(args.plot_out))
    if args.ckpt:
        record_dream_gif(
            Path(args.ckpt),
            args.task,
            Path(args.gif_out),
            seed=args.seed,
            horizon_override=(args.horizon if args.horizon > 0 else None),
            disturb_at=(args.disturb_at if args.disturb_at >= 0 else None),
            fps=args.fps,
        )
