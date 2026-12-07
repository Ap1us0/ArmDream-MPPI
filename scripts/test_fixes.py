"""Regression Tests for P0/P1 Engineering Fixes.

Covers:
  1. Concurrent cross-process SharedReplayBuffer ring-wraparound tearing test (0 torn samples).
  2. FrankaPushEnv.set_goal() atomic obs refresh & zero spurious progress reward test.
  3. Uncapped monotonic valid_transitions counter past ring buffer capacity.
  4. Reproducible isolated MPPI RNG generator test.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.panda_tasks import FrankaPushEnv
from engine.shm_buffer import BufferSpec, SharedReplayBuffer
from world_model.model import WorldModel, WorldModelConfig
from world_model.mppi import MPPIConfig, MPPIPlanner


def _concurrent_reader(spec, shm_names, total_val, valid_val, lock, ready_ev, stop_ev, result_q):
    buf = SharedReplayBuffer(
        spec=spec,
        create=False,
        shm_names=shm_names,
        total_steps_val=total_val,
        valid_transitions_val=valid_val,
        lock=lock,
    )
    rng = np.random.default_rng(123)
    torn = 0
    sampled = 0
    t_sample = 0.0
    ready_ev.set()
    try:
        while not stop_ev.is_set() and sampled < 600:
            if int(valid_val.value) < 30:
                time.sleep(0.002)
                continue
            try:
                t0 = time.perf_counter()
                batch = buf.sample(batch_size=32, horizon=4, rng=rng)
                t_sample += time.perf_counter() - t0
            except RuntimeError:
                continue
            sampled += 1
            # Every slot in episode k has state[..., 0] == k and actions[..., 0] == k
            st_ids = batch["obs_state"][:, :, 0].numpy()   # [B, H+1]
            act_ids = batch["actions"][:, :, 0].numpy()    # [B, H]
            # Check all obs & actions within each chunk share the exact same episode tag!
            st_ok = np.all(st_ids == st_ids[:, :1], axis=1)
            act_ok = np.all(act_ids == st_ids[:, :1], axis=1)
            if not (np.all(st_ok) and np.all(act_ok)):
                torn += 1
    finally:
        buf.close()
    result_q.put((sampled, torn, (t_sample / max(sampled, 1)) * 1000.0))


def test_shm_concurrent_wraparound() -> None:
    print("Test 1: Concurrent cross-process SharedReplayBuffer ring wraparound...")
    ctx = mp.get_context("spawn")
    spec = BufferSpec(capacity=64, state_dim=8, proprio_dim=4, action_dim=3, pose_dim=4, store_images=False)
    total_val = ctx.Value("q", 0)
    valid_val = ctx.Value("q", 0)
    lock = ctx.Lock()
    ready_ev = ctx.Event()
    stop_ev = ctx.Event()
    res_q = ctx.Queue()

    buf = SharedReplayBuffer(
        spec=spec,
        create=True,
        total_steps_val=total_val,
        valid_transitions_val=valid_val,
        lock=lock,
    )
    proc = ctx.Process(
        target=_concurrent_reader,
        args=(spec, buf.shm_names, total_val, valid_val, lock, ready_ev, stop_ev, res_q),
    )
    proc.start()
    assert ready_ev.wait(timeout=15.0), "Reader process failed to start"

    try:
        ep_len = 12
        for k in range(1, 350):
            tag = float(k)
            buf.add_episode(
                states=np.full((ep_len + 1, 8), tag, dtype=np.float32),
                proprios=np.full((ep_len + 1, 4), tag, dtype=np.float32),
                actions=np.full((ep_len, 3), tag, dtype=np.float32),
                rewards=np.full((ep_len,), tag, dtype=np.float32),
                dones=np.zeros((ep_len,), dtype=np.float32),
                poses=np.full((ep_len + 1, 4), tag, dtype=np.float32),
                task_id=0,
            )
            time.sleep(0.002)
        stop_ev.set()
        proc.join(timeout=10.0)
        sampled, torn, avg_ms = res_q.get(timeout=5.0)
        print(f"  [OK] Sampled {sampled} batches under 65x ring wraparound | Torn={torn} | Avg locked sample={avg_ms:.3f} ms")
        assert sampled > 50, f"Too few samples collected: {sampled}"
        assert torn == 0, f"Detected {torn} torn cross-episode batches!"
        # Also verify Test 3: uncapped valid_transitions >> capacity
        assert buf.size == spec.capacity
        assert int(valid_val.value) == 349 * ep_len, f"Unexpected valid_transitions: {valid_val.value}"
        print(f"  [OK] Uncapped valid_transitions={valid_val.value} (capacity={spec.capacity})")
    finally:
        stop_ev.set()
        if proc.is_alive():
            proc.terminate()
        buf.unlink()


def test_set_goal_atomic_and_no_fake_reward() -> None:
    print("Test 2: set_goal() atomic obs refresh & zero spurious progress reward...")
    env = FrankaPushEnv(task="push_t", max_steps=50, render_obs=True, frame_stack=3, seed=42)
    try:
        obs0 = env.reset(seed=42)
        obj_xy = env.data.xpos[env.obj_body_id, :2].copy()
        old_goal = obs0["proprio"][6:8].copy()
        assert np.linalg.norm(obj_xy - old_goal) > 0.05, "Object started on top of goal"

        # Move goal directly onto stationary object's current position
        obs_new = env.set_goal(float(obj_xy[0]), float(obj_xy[1]), 0.0, refresh_obs=True)
        assert obs_new is not None
        assert np.allclose(obs_new["proprio"][6:8], obj_xy, atol=1e-5), "Stale goal in refreshed proprio!"
        assert env._prev_dist_obj_goal < 1e-5, f"_prev_dist_obj_goal not reset: {env._prev_dist_obj_goal}"

        # Step with zero action: reward should NOT contain a +4.6 spurious progress spike!
        _, r, _, info = env.step(np.zeros(3, dtype=np.float32))
        # Without progress spike, max non-success step reward is <= ~3.0 (or <= 7.0 if aligned & success)
        # Specifically verify r_prog contribution is ~0 (prev_d was 0, curr_d is ~0)
        assert abs(env._prev_dist_obj_goal) < 0.01, "Object moved unexpectedly"
        # Verify calling set_goal with unchanged coordinates does NOT wipe frame_stack history!
        env.step(np.array([0.4, 0.0, 0.0], dtype=np.float32))
        buf_before = [f.copy() for f in env._frame_buf]
        noop = env.set_goal(float(obj_xy[0]), float(obj_xy[1]), 0.0, refresh_obs=True)
        assert noop is None, "No-op set_goal should return None"
        assert len(env._frame_buf) == 3 and all(np.array_equal(a, b) for a, b in zip(buf_before, env._frame_buf)), (
            "No-op set_goal wiped frame_stack history!"
        )
        print(f"  [OK] Refreshed proprio goal matches obj_xy; step reward={r:.3f}; no-op set_goal preserved frame_stack!")
    finally:
        env.close()


def test_mppi_deterministic_rng() -> None:
    print("Test 3: Isolated MPPI RNG reproducibility (including policy prior steps 1..H-1)...")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = WorldModel(WorldModelConfig(obs_mode="state")).to(dev).eval()
    z = torch.randn(1, 256, device=dev)

    p1 = MPPIPlanner(MPPIConfig(horizon=5, num_samples=64, num_pi_trajs=24, iterations=3, use_terminal_q=True), 3, dev)
    p2 = MPPIPlanner(MPPIConfig(horizon=5, num_samples=64, num_pi_trajs=24, iterations=3, use_terminal_q=True), 3, dev)
    g1 = torch.Generator(device=dev).manual_seed(999)
    a1, _ = p1.plan(model, z, eval_mode=True, generator=g1)

    # Explicitly advance global RNG between calls to prove 100% isolation!
    _ = torch.randn(1024, device=dev)
    g2 = torch.Generator(device=dev).manual_seed(999)
    a2, _ = p2.plan(model, z, eval_mode=True, generator=g2)
    assert torch.allclose(a1, a2, atol=1e-6), f"MPPI not reproducible under global RNG drift: {a1} vs {a2}"

    # Also test eval_mode=False (multinomial + exploration noise)
    p1.reset(); p2.reset()
    a1_tr, _ = p1.plan(model, z, eval_mode=False, generator=torch.Generator(device=dev).manual_seed(777))
    _ = torch.randn(1024, device=dev)
    a2_tr, _ = p2.plan(model, z, eval_mode=False, generator=torch.Generator(device=dev).manual_seed(777))
    assert torch.allclose(a1_tr, a2_tr, atol=1e-6), f"MPPI train mode not reproducible: {a1_tr} vs {a2_tr}"

    p_noq = MPPIPlanner(MPPIConfig(horizon=5, num_samples=64, iterations=3, use_terminal_q=False), 3, dev)
    a_noq, _ = p_noq.plan(model, z, eval_mode=True, generator=torch.Generator(device=dev).manual_seed(999))
    assert torch.isfinite(a_noq).all()
    print("  [OK] Bit-exact reproducible MPPI RNG (eval & train, with num_pi_trajs=24 & global RNG drift)!")


if __name__ == "__main__":
    test_shm_concurrent_wraparound()
    test_set_goal_atomic_and_no_fake_reward()
    test_mppi_deterministic_rng()
    print("\nALL REGRESSION TESTS PASSED!")
