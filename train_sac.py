"""Train Model-Free SAC / DrQ-v2 Baseline on the exact same Franka Panda Tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from envs.demo_script import collect_warmstart_demos
from envs.panda_tasks import FrankaPushEnv, TASK_TO_ID
from envs.vec_env import SubprocVecEnv
from engine.baselines.sac import SACAgent, SACConfig
from engine.shm_buffer import BufferSpec, SharedReplayBuffer


@torch.no_grad()
def eval_sac(
    agent: SACAgent,
    env: FrankaPushEnv,
    obs_mode: str,
    episodes: int = 10,
    max_steps: int = 120,
    seed_offset: int = 1000,
) -> tuple[float, float, float]:
    rets, succs = [], []
    for ep in range(episodes):
        obs = env.reset(seed=seed_offset + ep * 31)
        ep_ret, succ = 0.0, 0.0
        for _ in range(max_steps):
            if obs_mode == "vision":
                img = torch.from_numpy(obs["image"]).unsqueeze(0).to(agent.device)
                prop = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(agent.device)
                act = agent.act(obs_image=img, obs_proprio=prop, deterministic=True)
            else:
                st = torch.from_numpy(obs["state"]).unsqueeze(0).to(agent.device)
                act = agent.act(obs_state=st, deterministic=True)
            obs, r, done, info = env.step(act.squeeze(0).cpu().numpy())
            ep_ret += r
            if info["success"] > 0.5:
                succ = 1.0
            if done:
                break
        rets.append(ep_ret)
        succs.append(succ)
    return float(np.mean(rets)), float(np.std(rets)), float(np.mean(succs))


def main() -> None:
    p = argparse.ArgumentParser(description="Train SAC/DrQ-v2 Baseline")
    p.add_argument("--obs-mode", type=str, default="state", choices=["state", "vision"])
    p.add_argument("--frame-stack", type=int, default=3)
    p.add_argument("--demo-episodes", type=int, default=0)
    p.add_argument("--task", type=str, default="push_t")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--total-steps", type=int, default=40000)
    p.add_argument("--warmup-steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=8000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", type=str, default="sac_baseline")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    out_dir = Path("runs") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    img_channels = 3 * args.frame_stack if args.obs_mode == "vision" else 3
    cfg = SACConfig(
        obs_mode=args.obs_mode,
        state_dim=FrankaPushEnv.STATE_DIM,
        proprio_dim=FrankaPushEnv.PROPRIO_DIM,
        image_channels=img_channels,
        action_dim=FrankaPushEnv.ACTION_DIM,
    )
    agent = SACAgent(cfg, device=device)

    buf = SharedReplayBuffer(
        BufferSpec(
            capacity=150000,
            state_dim=FrankaPushEnv.STATE_DIM,
            proprio_dim=FrankaPushEnv.PROPRIO_DIM,
            action_dim=FrankaPushEnv.ACTION_DIM,
            pose_dim=FrankaPushEnv.POSE_DIM,
            image_channels=img_channels,
            store_images=(args.obs_mode == "vision"),
        ),
        create=True,
    )
    if args.demo_episodes > 0:
        dstat = collect_warmstart_demos(
            buf,
            tasks=[args.task],
            episodes_per_task=args.demo_episodes,
            obs_mode=args.obs_mode,
            frame_stack=args.frame_stack,
            max_steps=args.max_steps,
            seed=args.seed + 777,
        )
        print(
            f"[SAC Warm-Start] {dstat['demo_episodes']} eps | Ret={dstat['demo_return']:.1f} Succ={dstat['demo_success']*100:.1f}%",
            flush=True,
        )

    vec_env = SubprocVecEnv(
        tasks=[args.task] * args.num_envs,
        max_steps=args.max_steps,
        render_obs=(args.obs_mode == "vision"),
        frame_stack=args.frame_stack,
        seed=args.seed,
    )
    eval_env = FrankaPushEnv(
        task=args.task,
        max_steps=args.max_steps,
        render_obs=(args.obs_mode == "vision"),
        frame_stack=args.frame_stack,
        seed=1000,
    )

    try:
        obs = vec_env.reset()
        ep_states = [[obs["state"][i]] for i in range(args.num_envs)]
        ep_proprios = [[obs["proprio"][i]] for i in range(args.num_envs)]
        ep_poses = [[obs["pose"][i]] for i in range(args.num_envs)]
        ep_images = [[obs["image"][i]] for i in range(args.num_envs)] if args.obs_mode == "vision" else None
        ep_actions: list[list[np.ndarray]] = [[] for _ in range(args.num_envs)]
        ep_rewards: list[list[float]] = [[] for _ in range(args.num_envs)]
        ep_dones: list[list[float]] = [[] for _ in range(args.num_envs)]

        env_steps = 0
        next_eval = args.eval_every
        best_ret = -1e9
        rng = np.random.default_rng(args.seed)
        t0 = time.time()

        while env_steps < args.total_steps:
            if env_steps < args.warmup_steps:
                actions = np.random.uniform(-1.0, 1.0, size=(args.num_envs, FrankaPushEnv.ACTION_DIM)).astype(np.float32)
            else:
                if args.obs_mode == "vision":
                    img = torch.from_numpy(obs["image"]).to(device)
                    prop = torch.from_numpy(obs["proprio"]).to(device)
                    actions = agent.act(obs_image=img, obs_proprio=prop, deterministic=False).cpu().numpy()
                else:
                    st = torch.from_numpy(obs["state"]).to(device)
                    actions = agent.act(obs_state=st, deterministic=False).cpu().numpy()

            next_obs, rewards, dones, infos, final_obs_list = vec_env.step(actions)
            env_steps += args.num_envs

            for i in range(args.num_envs):
                ep_actions[i].append(actions[i])
                ep_rewards[i].append(float(rewards[i]))
                ep_dones[i].append(float(dones[i]))
                if dones[i]:
                    f_obs = final_obs_list[i]
                    ep_states[i].append(f_obs["state"])
                    ep_proprios[i].append(f_obs["proprio"])
                    ep_poses[i].append(f_obs["pose"])
                    if ep_images is not None:
                        ep_images[i].append(f_obs["image"])
                    buf.add_episode(
                        states=np.asarray(ep_states[i], dtype=np.float32),
                        proprios=np.asarray(ep_proprios[i], dtype=np.float32),
                        actions=np.asarray(ep_actions[i], dtype=np.float32),
                        rewards=np.asarray(ep_rewards[i], dtype=np.float32),
                        dones=np.asarray(ep_dones[i], dtype=np.float32),
                        poses=np.asarray(ep_poses[i], dtype=np.float32),
                        images=np.asarray(ep_images[i], dtype=np.uint8) if ep_images is not None else None,
                    )
                    ep_states[i] = [next_obs["state"][i]]
                    ep_proprios[i] = [next_obs["proprio"][i]]
                    ep_poses[i] = [next_obs["pose"][i]]
                    if ep_images is not None:
                        ep_images[i] = [next_obs["image"][i]]
                    ep_actions[i], ep_rewards[i], ep_dones[i] = [], [], []
                else:
                    ep_states[i].append(next_obs["state"][i])
                    ep_proprios[i].append(next_obs["proprio"][i])
                    ep_poses[i].append(next_obs["pose"][i])
                    if ep_images is not None:
                        ep_images[i].append(next_obs["image"][i])

            obs = next_obs

            if buf.size >= args.warmup_steps:
                for _ in range(args.num_envs):
                    batch = buf.sample(batch_size=args.batch_size, horizon=1, rng=rng)
                    agent.update(batch)

            if env_steps >= next_eval or env_steps >= args.total_steps:
                ret, std, succ = eval_sac(
                    agent, eval_env, args.obs_mode, episodes=args.eval_episodes, max_steps=args.max_steps
                )
                rec = {
                    "env_steps": env_steps,
                    "elapsed_sec": round(time.time() - t0, 1),
                    "sac/mean_return": ret,
                    "sac/mean_return_std": std,
                    "sac/mean_success": succ,
                }
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[SAC @ {env_steps:>6d}] Ret={ret:6.1f} +/- {std:4.1f} Succ={succ*100:4.1f}%", flush=True)
                if ret > best_ret:
                    best_ret = ret
                    torch.save({"cfg": cfg.__dict__, "state_dict": agent.state_dict(), "extra": rec}, out_dir / "best.pt")
                next_eval += args.eval_every
    finally:
        eval_env.close()
        vec_env.close()
        buf.unlink()


if __name__ == "__main__":
    main()
