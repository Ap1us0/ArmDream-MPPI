"""Windows-Native Multiprocessing Vectorized MuJoCo Environment (SubprocVecEnv).

Each worker process runs on its own CPU core of the 16-thread Xeon and owns its
own MuJoCo physics & OpenGL Renderer context, delivering high-FPS RGB + physics
rollouts to GPU 0's Batched MPPI Planner.
"""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
import numpy as np

from .panda_tasks import FrankaPushEnv


def _worker_loop(
    conn: Connection,
    task: str,
    max_steps: int,
    render_obs: bool,
    image_size: int,
    frame_stack: int,
    camera_name: str,
    seed: int,
) -> None:
    env = FrankaPushEnv(
        task=task,
        max_steps=max_steps,
        render_obs=render_obs,
        image_size=image_size,
        frame_stack=frame_stack,
        camera_name=camera_name,
        seed=seed,
    )
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs = env.reset(seed=payload)
                conn.send(obs)
            elif cmd == "step":
                obs, reward, done, info = env.step(payload)
                if done:
                    # Send terminal observation separately before auto-resetting
                    final_obs = obs
                    next_obs = env.reset()
                    conn.send((next_obs, reward, done, info, final_obs))
                else:
                    conn.send((obs, reward, done, info, None))
            elif cmd == "close":
                env.close()
                conn.close()
                break
    except EOFError:
        env.close()


class SubprocVecEnv:
    """Parallel MuJoCo environments across multiple CPU processes."""

    def __init__(
        self,
        tasks: list[str],
        max_steps: int = 120,
        render_obs: bool = False,
        image_size: int = 64,
        frame_stack: int = 1,
        camera_name: str = "iso_cam",
        seed: int = 0,
    ):
        self.num_envs = len(tasks)
        self.tasks = tasks
        self.render_obs = render_obs
        ctx = mp.get_context("spawn")
        self.parent_conns: list[Connection] = []
        self.procs: list[mp.Process] = []

        for i, task in enumerate(tasks):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(c_conn, task, max_steps, render_obs, image_size, frame_stack, camera_name, seed + i * 97),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            self.parent_conns.append(p_conn)
            self.procs.append(proc)

    def reset(self) -> dict[str, np.ndarray]:
        for conn in self.parent_conns:
            conn.send(("reset", None))
        obs_list = [conn.recv() for conn in self.parent_conns]
        return self._stack_obs(obs_list)

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[dict], list[dict[str, np.ndarray] | None]]:
        for conn, act in zip(self.parent_conns, actions):
            conn.send(("step", act))
        results = [conn.recv() for conn in self.parent_conns]
        obs_list, rewards, dones, infos, final_obs = zip(*results)
        return (
            self._stack_obs(list(obs_list)),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=bool),
            list(infos),
            list(final_obs),
        )

    @staticmethod
    def _stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def close(self) -> None:
        for conn in self.parent_conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
