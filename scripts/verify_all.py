"""End-to-End Verification Suite for ArmDream-MPPI (Envs, VecEnv, SHM Buffer, Dual-GPU WM)."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.panda_tasks import FrankaPushEnv, TASK_LIST
from envs.vec_env import SubprocVecEnv
from engine.shm_buffer import BufferSpec, SharedReplayBuffer
from engine.baselines.sac import SACAgent, SACConfig
from world_model.model import WorldModel, WorldModelConfig
from world_model.mppi import MPPIConfig, MPPIPlanner
from world_model.trainer import TrainerConfig, WorldModelTrainer


def test_envs_and_preview() -> None:
    print("1. Testing all 4 Franka Panda MuJoCo tasks & saving preview grid...")
    imgs = []
    for task in TASK_LIST:
        env = FrankaPushEnv(task=task, max_steps=60, render_obs=True, seed=0)
        obs = env.reset()
        assert obs["state"].shape == (FrankaPushEnv.STATE_DIM,)
        assert obs["proprio"].shape == (FrankaPushEnv.PROPRIO_DIM,)
        assert obs["pose"].shape == (FrankaPushEnv.POSE_DIM,)
        assert obs["image"].shape == (3, 64, 64) and obs["image"].dtype == np.uint8
        for _ in range(10):
            obs, r, done, info = env.step(np.array([0.4, 0.0, -0.2], dtype=np.float32))
            assert np.isfinite(r)
        rgb = env.render_rgb(width=320, height=240, camera="iso_cam")
        imgs.append(rgb)
        env.close()
        print(f"   [OK] {task}: last_reward={r:.3f}, dist={info['dist_obj_goal']:.3f}m")

    top = np.concatenate([imgs[0], imgs[1]], axis=1)
    bot = np.concatenate([imgs[2], imgs[3]], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    out = ROOT / "assets" / "env_previews.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out)
    print(f"   Saved 4-task preview grid -> {out}")


def test_vec_env_fps() -> None:
    print("2. Benchmarking 8-worker SubprocVecEnv (64x64 RGB)...")
    vec = SubprocVecEnv(tasks=TASK_LIST * 2, max_steps=60, render_obs=True, image_size=64, seed=1)
    obs = vec.reset()
    t0 = time.time()
    n_steps = 40
    for _ in range(n_steps):
        acts = np.random.uniform(-1, 1, size=(8, 3)).astype(np.float32)
        obs, rews, dones, infos, _ = vec.step(acts)
    dt = time.time() - t0
    fps = (n_steps * 8) / dt
    vec.close()
    print(f"   [OK] 8-worker Vision MuJoCo throughput: {fps:.1f} env-steps/sec")


def test_world_model_and_mppi() -> None:
    print("3. Testing WorldModel (State & Vision), FP16 AMP Trainer, MPPI, and SAC...")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for mode in ("state", "vision"):
        cfg = WorldModelConfig(obs_mode=mode, num_tasks=4, use_visual_decoder=(mode == "vision"))
        model = WorldModel(cfg).to(dev)
        trainer = WorldModelTrainer(model, TrainerConfig(use_amp=True), device=dev)
        planner = MPPIPlanner(MPPIConfig(horizon=5, num_samples=64, iterations=3), action_dim=3, device=dev)

        buf = SharedReplayBuffer(BufferSpec(capacity=2000, store_images=(mode == "vision")), create=True)
        for ep in range(4):
            T = 30
            buf.add_episode(
                states=np.random.randn(T + 1, 24).astype(np.float32),
                proprios=np.random.randn(T + 1, 10).astype(np.float32),
                actions=np.random.uniform(-1, 1, (T, 3)).astype(np.float32),
                rewards=np.random.randn(T).astype(np.float32),
                dones=np.zeros(T, dtype=np.float32),
                poses=np.random.randn(T + 1, 7).astype(np.float32),
                task_id=ep % 4,
                images=np.random.randint(0, 255, (T + 1, 3, 64, 64), dtype=np.uint8) if mode == "vision" else None,
            )
        batch = buf.sample(batch_size=16, horizon=5)
        stats = trainer.update(batch)
        assert all(np.isfinite(v) for v in stats.values()), f"Non-finite stats: {stats}"

        with torch.no_grad():
            if mode == "vision":
                z = model.encode(
                    obs_image=batch["obs_image"][:2, 0].to(dev),
                    obs_proprio=batch["obs_proprio"][:2, 0].to(dev),
                    task=batch["task"][:2].to(dev),
                )
            else:
                z = model.encode(obs_state=batch["obs_state"][:2, 0].to(dev), task=batch["task"][:2].to(dev))
            act, diag = planner.plan(
                model,
                z,
                task=batch["task"][:2].to(dev),
                virtual_obstacle=(0.48, 0.0, 0.08, 5.0),
                custom_goal=(0.56, 0.10, 2.0),
                return_diagnostics=True,
            )
            assert act.shape == (2, 3) and torch.isfinite(act).all()
            if mode == "vision":
                assert "dream_frames" in diag and diag["dream_frames"].shape == (2, 5, 3, 64, 64)

        sac = SACAgent(SACConfig(obs_mode=mode), device=dev)
        sac_stats = sac.update(batch)
        assert all(np.isfinite(v) for v in sac_stats.values())
        buf.unlink()
        print(f"   [OK] mode={mode}: wm_loss={stats['wm_loss']:.3f}, dec={stats['decoder_loss']:.4f}, pose={stats['pose_loss']:.4f}")

    print("ALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    test_envs_and_preview()
    test_vec_env_fps()
    test_world_model_and_mppi()
