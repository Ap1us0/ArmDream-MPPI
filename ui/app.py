"""Gradio Real-Time 'Robot's Dream' Interactive Console (v3 Studio Edition).

Features:
- Studio Franka Emika Panda 67-mesh MuJoCo scene + multi-camera switcher (iso/front/top/wrist).
- Click directly on the MPPI Tactical Map to place a Zero-Shot Virtual Keep-Out Obstacle
  or drag a Zero-Shot Custom Goal (no retraining!).
- One-click Full Episode MP4 Video Playback (Real World + Tactical Map + Decoded Dream Strip).
- Live Reward vs Predicted Reward & Physical Surprise curves + Dual RTX 2080 Ti telemetry.

Launch:
  .venv/Scripts/python.exe ui/app.py --port 7860
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import gradio as gr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.panda_tasks import FrankaPushEnv, TASK_LIST, TASK_TO_ID
from engine.telemetry import get_system_telemetry
from world_model.model import WorldModel, WorldModelConfig
from world_model.mppi import MPPIConfig, MPPIPlanner


MAP_SIZE = 280


def discover_checkpoints() -> list[str]:
    runs_dir = ROOT / "runs"
    if not runs_dir.exists():
        return []
    all_ckpts = sorted(runs_dir.glob("*/best.pt")) + sorted(runs_dir.glob("*/latest.pt"))
    rels = [str(p.relative_to(ROOT)) for p in all_ckpts]
    # Prioritize Studio 67-mesh final & v3 checkpoints at the top of the UI dropdown
    priority = [r for r in rels if ("final_" in r or "v3_studio_" in r) and r.endswith("best.pt")]
    others = [r for r in rels if r not in priority]
    return priority + others


def px_to_world(px: int, py: int, size: int = MAP_SIZE) -> tuple[float, float]:
    """Convert pixel click on Tactical Map to tabletop (x, y) coordinates."""
    x = 0.22 + (px - 12) / (size - 24) * (0.84 - 0.22)
    y = 0.32 - (py - 12) / (size - 24) * 0.64
    return float(np.clip(x, 0.26, 0.78)), float(np.clip(y, -0.26, 0.26))


def draw_tactical_map(
    obj_xy: np.ndarray,
    goal_xy: np.ndarray,
    ee_xyz: np.ndarray,
    imagined_poses: np.ndarray | None = None,
    top_k: int = 8,
    virtual_obs: tuple[float, float, float] | None = None,
    custom_goal: tuple[float, float] | None = None,
    size: int = MAP_SIZE,
) -> np.ndarray:
    """Render a crisp top-down tabletop tactical map with MPPI trajectory bundle."""
    img = Image.new("RGB", (size, size), (26, 30, 38))
    draw = ImageDraw.Draw(img)

    def to_px(x: float, y: float) -> tuple[int, int]:
        px = int((x - 0.22) / (0.84 - 0.22) * (size - 24) + 12)
        py = int((0.32 - y) / 0.64 * (size - 24) + 12)
        return max(4, min(size - 4, px)), max(4, min(size - 4, py))

    # Subtle dark-studio grid
    for gx in np.linspace(0.25, 0.80, 6):
        p0, p1 = to_px(gx, -0.30), to_px(gx, 0.30)
        draw.line([p0, p1], fill=(44, 50, 62), width=1)
    for gy in np.linspace(-0.25, 0.25, 6):
        p0, p1 = to_px(0.25, gy), to_px(0.80, gy)
        draw.line([p0, p1], fill=(44, 50, 62), width=1)

    # Goal zone
    gx, gy = custom_goal if custom_goal is not None else (float(goal_xy[0]), float(goal_xy[1]))
    gpx, gpy = to_px(gx, gy)
    r_g = 14
    draw.ellipse([gpx - r_g, gpy - r_g, gpx + r_g, gpy + r_g], fill=(22, 101, 52), outline=(52, 211, 153), width=2)

    # Virtual keep-out obstacle
    if virtual_obs is not None:
        ox, oy, orad = virtual_obs
        opx, opy = to_px(ox, oy)
        r_px = max(8, int(orad / 0.64 * (size - 24)))
        draw.ellipse([opx - r_px, opy - r_px, opx + r_px, opy + r_px], fill=(127, 29, 29), outline=(248, 113, 113), width=2)

    # MPPI imagined trajectories (red=rejected, green=elite object, orange=EE fan)
    if imagined_poses is not None and imagined_poses.ndim == 3:
        num_traj = imagined_poses.shape[0]
        for idx in range(top_k, num_traj):
            pts = [to_px(float(obj_xy[0]), float(obj_xy[1]))]
            for h in range(imagined_poses.shape[1]):
                pts.append(to_px(float(imagined_poses[idx, h, 0]), float(imagined_poses[idx, h, 1])))
            draw.line(pts, fill=(220, 80, 80), width=1)
        for idx in range(min(top_k, num_traj) - 1, -1, -1):
            pts = [to_px(float(obj_xy[0]), float(obj_xy[1]))]
            for h in range(imagined_poses.shape[1]):
                pts.append(to_px(float(imagined_poses[idx, h, 0]), float(imagined_poses[idx, h, 1])))
            color = (52, 211, 153) if idx == 0 else (34, 150, 110)
            draw.line(pts, fill=color, width=(3 if idx == 0 else 1))
            if imagined_poses.shape[2] >= 6:
                ee_pts = [to_px(float(ee_xyz[0]), float(ee_xyz[1]))]
                for h in range(imagined_poses.shape[1]):
                    ee_pts.append(to_px(float(imagined_poses[idx, h, 4]), float(imagined_poses[idx, h, 5])))
                ee_col = (251, 146, 60) if idx == 0 else (194, 100, 35)
                draw.line(ee_pts, fill=ee_col, width=(2 if idx == 0 else 1))

    # Real object
    opx, opy = to_px(float(obj_xy[0]), float(obj_xy[1]))
    draw.rectangle([opx - 7, opy - 7, opx + 7, opy + 7], fill=(59, 130, 246), outline=(191, 219, 254), width=2)

    # Real Franka pusher tip
    epx, epy = to_px(float(ee_xyz[0]), float(ee_xyz[1]))
    draw.ellipse([epx - 5, epy - 5, epx + 5, epy + 5], fill=(249, 115, 22), outline=(255, 237, 213), width=2)

    draw.text((8, 6), "Click Map: Place Virtual Obs / Goal", fill=(203, 213, 225))
    return np.asarray(img)


def make_dream_strip(real_obs_img: np.ndarray | None, dream_frames: np.ndarray | None) -> np.ndarray:
    """Create horizontal strip: [Real Obs t] | [Dream t+1] ... [Dream t+H]."""
    tile = 96
    pad = 6
    if dream_frames is None:
        canvas = Image.new("RGB", (tile * 4 + pad * 5, tile + 28), (20, 24, 31))
        d = ImageDraw.Draw(canvas)
        d.text((12, tile // 2), "Visual Dream Decoder active in Vision-mode checkpoints", fill=(180, 190, 205))
        return np.asarray(canvas)

    horizon = dream_frames.shape[0]
    n_tiles = horizon + (1 if real_obs_img is not None else 0)
    canvas = Image.new("RGB", (n_tiles * tile + (n_tiles + 1) * pad, tile + 28), (20, 24, 31))
    draw = ImageDraw.Draw(canvas)

    col = 0
    if real_obs_img is not None:
        rgb = np.transpose(real_obs_img[-3:], (1, 2, 0))
        im = Image.fromarray(rgb.astype(np.uint8)).resize((tile, tile), Image.NEAREST)
        x0 = pad + col * (tile + pad)
        canvas.paste(im, (x0, 22))
        draw.text((x0 + 4, 4), "Real t", fill=(125, 211, 252))
        col += 1

    for h in range(horizon):
        fr = (np.clip(np.transpose(dream_frames[h], (1, 2, 0)), 0.0, 1.0) * 255.0).astype(np.uint8)
        im = Image.fromarray(fr).resize((tile, tile), Image.BILINEAR)
        x0 = pad + col * (tile + pad)
        canvas.paste(im, (x0, 22))
        draw.text((x0 + 4, 4), f"Dream t+{h+1}", fill=(110, 231, 183))
        col += 1

    return np.asarray(canvas)


def make_diagnostics_plot(pred_rews: list[float], real_rews: list[float], surprises: list[float]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 2.6), dpi=100)
    fig.patch.set_facecolor("#ffffff")
    steps = list(range(len(real_rews)))
    ax1.plot(steps, real_rews, label="Real Reward", color="#2563eb", lw=2)
    if pred_rews:
        ax1.plot(steps[: len(pred_rews)], pred_rews, label="WM Predicted", color="#10b981", ls="--", lw=1.8)
    ax1.set_title("Reward: Real vs World Model")
    ax1.set_xlabel("Step")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.plot(steps[: len(surprises)], surprises, label="Latent Surprise ||z_hat - z||", color="#ef4444", lw=2)
    ax2.set_title("Physical Surprise (Spikes on Disturbance)")
    ax2.set_xlabel("Step")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


class InteractiveSession:
    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model: WorldModel | None = None
        self.planner: MPPIPlanner | None = None
        self.obs_mode = "state"
        self.frame_stack = 1
        self.obs_camera = "iso_cam"
        self.env: FrankaPushEnv | None = None
        self.obs: dict[str, np.ndarray] | None = None
        self.task = "push_t"
        self.pred_z_next: torch.Tensor | None = None
        self.real_rews: list[float] = []
        self.pred_rews: list[float] = []
        self.surprises: list[float] = []
        self.total_return = 0.0
        self.loaded_ckpt = ""

    def load_checkpoint(self, ckpt_rel: str, task: str) -> str:
        if not ckpt_rel:
            return "No checkpoint selected."
        ckpt_path = ROOT / ckpt_rel
        if not ckpt_path.exists():
            return f"Checkpoint not found: {ckpt_path}"
        data = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        wm_cfg = WorldModelConfig(**data["wm_cfg"])
        mppi_cfg = MPPIConfig(**data.get("mppi_cfg", {}))
        self.model = WorldModel(wm_cfg).to(self.device)
        self.model.load_state_dict(data["model_state_dict"], strict=True)
        self.model.eval()
        self.planner = MPPIPlanner(mppi_cfg, action_dim=wm_cfg.action_dim, device=self.device)
        self.obs_mode = wm_cfg.obs_mode
        self.frame_stack = max(1, wm_cfg.image_channels // 3)
        self.obs_camera = getattr(wm_cfg, "camera_name", "iso_cam")
        self.loaded_ckpt = ckpt_rel
        self.reset_env(task)
        return f"Loaded `{ckpt_rel}` | mode={self.obs_mode} (cam={self.obs_camera}, stack={self.frame_stack}) | env_steps={data.get('env_steps', '?')} | device={self.device}"

    def reset_env(self, task: str) -> None:
        if self.env is not None:
            self.env.close()
        self.task = task
        self.env = FrankaPushEnv(
            task=task,
            max_steps=150,
            render_obs=(self.obs_mode == "vision"),
            frame_stack=self.frame_stack,
            camera_name=self.obs_camera,
            seed=np.random.randint(0, 10000),
        )
        self.obs = self.env.reset()
        if self.planner is not None:
            self.planner.reset()
        self.pred_z_next = None
        self.real_rews.clear()
        self.pred_rews.clear()
        self.surprises.clear()
        self.total_return = 0.0

    @torch.no_grad()
    def _single_step(
        self,
        mode: str,
        vobs_tuple,
        cgoal_tuple,
    ) -> tuple[dict, dict[str, torch.Tensor]]:
        assert self.env is not None and self.obs is not None
        last_diag: dict[str, torch.Tensor] = {}

        if self.model is not None and self.planner is not None and mode != "Random":
            tid = TASK_TO_ID[self.task] if self.model.cfg.num_tasks > 1 else 0
            task_t = torch.tensor([tid], dtype=torch.long, device=self.device) if self.model.cfg.num_tasks > 1 else None
            if self.obs_mode == "vision":
                img_t = torch.from_numpy(self.obs["image"]).unsqueeze(0).to(self.device)
                prop_t = torch.from_numpy(self.obs["proprio"]).unsqueeze(0).to(self.device)
                z = self.model.encode(obs_image=img_t, obs_proprio=prop_t, task=task_t, augment=False)
            else:
                st_t = torch.from_numpy(self.obs["state"]).unsqueeze(0).to(self.device)
                z = self.model.encode(obs_state=st_t, task=task_t)

            if self.pred_z_next is not None:
                self.surprises.append(float(torch.norm(self.pred_z_next - z, dim=-1).item()))
            else:
                self.surprises.append(0.0)

            if mode == "Full WM + MPPI":
                act_t, last_diag = self.planner.plan(
                    self.model,
                    z,
                    task=task_t,
                    eval_mode=True,
                    virtual_obstacle=vobs_tuple,
                    custom_goal=cgoal_tuple,
                    return_diagnostics=True,
                )
            else:
                act_t, _, _ = self.model.pi(z, task=task_t, deterministic=True)

            self.pred_rews.append(float(self.model.reward(z, act_t, task=task_t).item()))
            self.pred_z_next = self.model.next_latent(z, act_t, task=task_t)
            action = act_t.squeeze(0).cpu().numpy()
        else:
            action = np.random.uniform(-1.0, 1.0, size=(3,)).astype(np.float32)

        self.obs, r, done, info = self.env.step(action)
        self.real_rews.append(r)
        self.total_return += r
        info["done"] = done
        return info, last_diag

    def step_n(
        self,
        n_steps: int,
        mode: str,
        camera: str,
        use_vobs: bool,
        vobs_x: float,
        vobs_y: float,
        vobs_r: float,
        use_cgoal: bool,
        cgoal_x: float,
        cgoal_y: float,
        disturb: bool = False,
        record_video: bool = False,
    ):
        if self.env is None:
            self.reset_env(self.task)
        assert self.env is not None and self.obs is not None

        if disturb:
            self.env.apply_disturbance()
        if use_cgoal:
            refreshed = self.env.set_goal(cgoal_x, cgoal_y, refresh_obs=True)
            if refreshed is not None:
                self.obs = refreshed

        vobs_tuple = (vobs_x, vobs_y, vobs_r, 10.0) if use_vobs else None
        cgoal_tuple = (cgoal_x, cgoal_y, 3.0) if use_cgoal else None

        last_diag: dict[str, torch.Tensor] = {}
        last_info = {
            "obj_xy": self.env.data.xpos[self.env.obj_body_id, :2].copy(),
            "goal_xy": self.env.goal_pos.copy(),
            "ee_xyz": self.env.data.site_xpos[self.env.site_id].copy(),
            "success": 0.0,
            "dist_obj_goal": 0.0,
            "done": False,
        }
        vid_frames = []

        for s in range(n_steps):
            last_info, last_diag = self._single_step(mode, vobs_tuple, cgoal_tuple)
            if record_video and (s % 2 == 0):
                rgb = self.env.render_rgb(width=360, height=MAP_SIZE, camera=camera)
                poses = last_diag["poses"][0].cpu().numpy() if "poses" in last_diag else None
                tk = int(last_diag["top_k"].item()) if "top_k" in last_diag else 8
                tac = draw_tactical_map(
                    last_info["obj_xy"],
                    last_info["goal_xy"],
                    last_info["ee_xyz"],
                    poses,
                    top_k=tk,
                    virtual_obs=(vobs_x, vobs_y, vobs_r) if use_vobs else None,
                    custom_goal=(cgoal_x, cgoal_y) if use_cgoal else None,
                    size=MAP_SIZE,
                )
                top_row = np.concatenate([rgb, tac], axis=1)
                if "dream_frames" in last_diag:
                    strip = make_dream_strip(self.obs.get("image"), last_diag["dream_frames"][0].cpu().numpy())
                    sh = int(strip.shape[0] * top_row.shape[1] / strip.shape[1])
                    sh = sh - (sh % 2)
                    strip_rs = np.asarray(Image.fromarray(strip).resize((top_row.shape[1], sh)))
                    vid_frames.append(np.concatenate([top_row, strip_rs], axis=0))
                else:
                    vid_frames.append(top_row)
            if last_info["done"]:
                break

        real_rgb = self.env.render_rgb(width=384, height=MAP_SIZE, camera=camera)
        dream_frames = last_diag["dream_frames"][0].cpu().numpy() if "dream_frames" in last_diag else None
        dream_strip = make_dream_strip(self.obs.get("image"), dream_frames)
        imagined_poses = last_diag["poses"][0].cpu().numpy() if "poses" in last_diag else None
        top_k = int(last_diag["top_k"].item()) if "top_k" in last_diag else 8
        tac_map = draw_tactical_map(
            obj_xy=last_info["obj_xy"],
            goal_xy=last_info["goal_xy"],
            ee_xyz=last_info["ee_xyz"],
            imagined_poses=imagined_poses,
            top_k=top_k,
            virtual_obs=(vobs_x, vobs_y, vobs_r) if use_vobs else None,
            custom_goal=(cgoal_x, cgoal_y) if use_cgoal else None,
            size=MAP_SIZE,
        )
        fig = make_diagnostics_plot(self.pred_rews, self.real_rews, self.surprises)

        video_path = None
        if record_video and vid_frames:
            tmp_mp4 = Path(tempfile.gettempdir()) / "armdream_episode.mp4"
            imageio.mimsave(tmp_mp4, vid_frames, fps=10)
            video_path = str(tmp_mp4)

        tel = get_system_telemetry()
        gpu_lines = [
            f"GPU {g['index']} ({g['name']}): {g['util_pct']}% | {g['mem_used_mb']}/{g['mem_total_mb']} MB | {g['temp_c']}C"
            for g in tel.get("gpus", [])
        ]
        status = (
            f"**Step:** {self.env.step_count}/{self.env.max_steps} | "
            f"**Return:** {self.total_return:.1f} | "
            f"**Dist to Goal:** {last_info['dist_obj_goal']*100:.1f} cm | "
            f"**Success:** {'YES' if last_info['success'] > 0.5 else 'No'}\n\n"
            f"**RAM:** {tel['ram_used_gb']}/{tel['ram_total_gb']} GB | " + " | ".join(gpu_lines)
        )
        return real_rgb, tac_map, dream_strip, fig, status, video_path


def build_ui() -> gr.Blocks:
    sess = InteractiveSession()
    ckpts = discover_checkpoints()
    default_ckpt = ckpts[0] if ckpts else ""

    with gr.Blocks(title="ArmDream-MPPI v3 | Studio World Model & Dream Console") as demo:
        gr.Markdown(
            "# ArmDream-MPPI v3: Official Franka Panda Latent World Model & 'Dream' Console\n"
            "67-Mesh Menagerie Franka Panda · Dual RTX 2080 Ti Async TD-MPC2 · Stop-Grad Dream Decoder · Click-to-Replan"
        )

        with gr.Row():
            ckpt_dd = gr.Dropdown(choices=ckpts, value=default_ckpt, label="Trained Checkpoint", scale=3)
            task_dd = gr.Dropdown(choices=TASK_LIST, value="push_t", label="Task", scale=1)
            mode_dd = gr.Dropdown(choices=["Full WM + MPPI", "Policy-Only", "Random"], value="Full WM + MPPI", label="Mode", scale=1)
            cam_dd = gr.Dropdown(choices=["iso_cam", "front_cam", "top_cam", "wrist_cam"], value="iso_cam", label="Camera", scale=1)
            load_btn = gr.Button("Load & Reset", variant="primary", scale=1)

        load_msg = gr.Markdown("Select a checkpoint and click **Load & Reset**.")

        with gr.Row():
            real_img = gr.Image(label="Real Studio Franka Panda View", height=290)
            tactical_img = gr.Image(label="MPPI Tactical Map (Click to Place Virtual Obs / Goal!)", height=290)

        dream_img = gr.Image(label="Robot's 'Dream' — Decoded Imagined Future Frames (t+1 .. t+H)", height=145)

        with gr.Row():
            step1_btn = gr.Button("Step +1")
            step10_btn = gr.Button("Step +10", variant="primary")
            video_btn = gr.Button("Run Episode Video (Real + Dream MP4)", variant="primary")
            disturb_btn = gr.Button("Apply Physical Impulse!", variant="stop")
            reset_btn = gr.Button("Reset Episode")

        with gr.Accordion("Zero-Shot Test-Time Replanning (Click Map OR Adjust Sliders)", open=True):
            click_mode = gr.Radio(
                choices=["Click sets Virtual Obstacle", "Click sets Custom Goal"],
                value="Click sets Virtual Obstacle",
                label="Tactical Map Click Action",
            )
            with gr.Row():
                use_vobs = gr.Checkbox(label="Enable Virtual Keep-Out Obstacle", value=False)
                vobs_x = gr.Slider(0.28, 0.76, value=0.48, step=0.01, label="Virtual Obs X")
                vobs_y = gr.Slider(-0.24, 0.24, value=0.0, step=0.01, label="Virtual Obs Y")
                vobs_r = gr.Slider(0.04, 0.14, value=0.085, step=0.005, label="Virtual Obs Radius")
            with gr.Row():
                use_cgoal = gr.Checkbox(label="Override Goal Zero-Shot", value=False)
                cgoal_x = gr.Slider(0.32, 0.76, value=0.56, step=0.01, label="Custom Goal X")
                cgoal_y = gr.Slider(-0.24, 0.24, value=0.10, step=0.01, label="Custom Goal Y")

        with gr.Row():
            episode_vid = gr.Video(label="Full Episode Playback (Real + MPPI Map + Dream Strip)", height=320)
            diag_plot = gr.Plot(label="Real-Time World Model Diagnostics")

        status_md = gr.Markdown("")

        common_inputs = [mode_dd, cam_dd, use_vobs, vobs_x, vobs_y, vobs_r, use_cgoal, cgoal_x, cgoal_y]
        common_outputs = [real_img, tactical_img, dream_img, diag_plot, status_md, episode_vid]

        def on_load(c, t, *rest):
            msg = sess.load_checkpoint(c, t)
            r = sess.step_n(1, *rest)
            return (msg, *r)

        def on_reset(t, *rest):
            sess.reset_env(t)
            return sess.step_n(1, *rest)

        def on_map_click(evt: gr.SelectData, cmode, mode, cam, uv, vx, vy, vr, ug, gx, gy):
            wx, wy = px_to_world(evt.index[0], evt.index[1], size=MAP_SIZE)
            if cmode == "Click sets Virtual Obstacle":
                uv, vx, vy = True, round(wx, 3), round(wy, 3)
            else:
                ug, gx, gy = True, round(wx, 3), round(wy, 3)
            res = sess.step_n(1, mode, cam, uv, vx, vy, vr, ug, gx, gy)
            return (uv, vx, vy, ug, gx, gy, *res)

        load_btn.click(on_load, inputs=[ckpt_dd, task_dd, *common_inputs], outputs=[load_msg, *common_outputs])
        reset_btn.click(on_reset, inputs=[task_dd, *common_inputs], outputs=common_outputs)
        step1_btn.click(lambda *a: sess.step_n(1, *a), inputs=common_inputs, outputs=common_outputs)
        step10_btn.click(lambda *a: sess.step_n(10, *a), inputs=common_inputs, outputs=common_outputs)
        video_btn.click(lambda *a: sess.step_n(80, *a, record_video=True), inputs=common_inputs, outputs=common_outputs)
        disturb_btn.click(lambda *a: sess.step_n(10, *a, disturb=True), inputs=common_inputs, outputs=common_outputs)
        tactical_img.select(
            on_map_click,
            inputs=[click_mode, *common_inputs],
            outputs=[use_vobs, vobs_x, vobs_y, use_cgoal, cgoal_x, cgoal_y, *common_outputs],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share, theme=gr.themes.Soft())
