"""Zero-Copy Shared-Memory Sequence Replay Buffer (Windows & Linux native).

Uses Python's multiprocessing.shared_memory so GPU 0 (Actor) and GPU 1 (Learner)
can run in separate processes and share hundreds of thousands of visual transitions
directly in the workstation's 112 GB RAM without disk I/O or CUDA IPC issues.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Lock, Value
from multiprocessing.shared_memory import SharedMemory
import numpy as np
import torch


@dataclass
class BufferSpec:
    capacity: int = 200_000
    state_dim: int = 24
    proprio_dim: int = 10
    action_dim: int = 3
    pose_dim: int = 7
    image_channels: int = 3
    image_size: int = 64
    store_images: bool = False


class SharedReplayBuffer:
    """Ring buffer backed by multiprocessing.shared_memory for horizon-H sampling."""

    def __init__(
        self,
        spec: BufferSpec,
        create: bool = True,
        shm_names: dict[str, str] | None = None,
        total_steps_val: Value | None = None,
        valid_transitions_val: Value | None = None,
        lock: object | None = None,
    ):
        self.spec = spec
        self.create = create
        self._shms: dict[str, SharedMemory] = {}
        self.shm_names: dict[str, str] = {} if shm_names is None else dict(shm_names)
        self.total_steps = total_steps_val if total_steps_val is not None else Value("q", 0)
        self.valid_transitions = valid_transitions_val if valid_transitions_val is not None else Value("q", 0)
        self.lock = lock if lock is not None else Lock()

        cap = spec.capacity
        shapes_dtypes: dict[str, tuple[tuple[int, ...], np.dtype]] = {
            "states": ((cap, spec.state_dim), np.float32),
            "proprios": ((cap, spec.proprio_dim), np.float32),
            "actions": ((cap, spec.action_dim), np.float32),
            "rewards": ((cap,), np.float32),
            "dones": ((cap,), np.float32),
            "poses": ((cap, spec.pose_dim), np.float32),
            "tasks": ((cap,), np.int64),
            "episode_ids": ((cap,), np.int64),
        }
        if spec.store_images:
            shapes_dtypes["images"] = (
                (cap, spec.image_channels, spec.image_size, spec.image_size),
                np.uint8,
            )

        self.arrays: dict[str, np.ndarray] = {}
        for key, (shape, dtype) in shapes_dtypes.items():
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            if create:
                shm = SharedMemory(create=True, size=nbytes)
                self.shm_names[key] = shm.name
            else:
                shm = SharedMemory(name=self.shm_names[key], create=False)
            self._shms[key] = shm
            arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            if create:
                if key == "episode_ids":
                    arr.fill(-1)
                elif key != "images":
                    arr.fill(0)
            self.arrays[key] = arr

        self._local_episode_counter = 1

    @property
    def memory_gb(self) -> float:
        total_bytes = sum(arr.nbytes for arr in self.arrays.values())
        return total_bytes / (1024.0 ** 3)

    @property
    def size(self) -> int:
        return min(int(self.total_steps.value), self.spec.capacity)

    def add_episode(
        self,
        states: np.ndarray,
        proprios: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        poses: np.ndarray,
        task_id: int = 0,
        images: np.ndarray | None = None,
    ) -> int:
        """Append a full episode of length T+1 obs and T actions/rewards/dones.

        Stores T+1 consecutive slots in the ring buffer with a shared episode_id,
        so any chunk [i .. i+H] with identical episode_id is guaranteed contiguous.
        If the episode would wrap around the end of the buffer, we pad the tail
        with episode_id=-1 and write from index 0 so slicing is always contiguous!
        """
        ep_len = len(actions)
        n_slots = ep_len + 1
        cap = self.spec.capacity
        assert n_slots < cap // 2, f"Episode length {n_slots} too large for capacity {cap}"

        with self.lock:
            cur_total = int(self.total_steps.value)
            ptr = cur_total % cap
            if ptr + n_slots > cap:
                # Invalidate tail slots and wrap cleanly to 0
                self.arrays["episode_ids"][ptr:cap] = -1
                cur_total += cap - ptr
                ptr = 0

            sl = slice(ptr, ptr + n_slots)
            sl_act = slice(ptr, ptr + ep_len)

            # Invalidate first, write payload, then publish episode_ids
            self.arrays["episode_ids"][sl] = -1

            self.arrays["states"][sl] = states
            self.arrays["proprios"][sl] = proprios
            self.arrays["poses"][sl] = poses
            self.arrays["tasks"][sl] = task_id
            self.arrays["actions"][sl_act] = actions
            self.arrays["rewards"][sl_act] = rewards
            self.arrays["dones"][sl_act] = dones
            # Last slot dummy action/reward/done
            self.arrays["actions"][ptr + ep_len] = 0.0
            self.arrays["rewards"][ptr + ep_len] = 0.0
            self.arrays["dones"][ptr + ep_len] = 1.0

            if self.spec.store_images and images is not None:
                self.arrays["images"][sl] = images

            ep_id = self._local_episode_counter
            self._local_episode_counter += 1
            self.arrays["episode_ids"][sl] = ep_id
            self.total_steps.value = cur_total + n_slots
            self.valid_transitions.value = int(self.valid_transitions.value) + ep_len
        return ep_len

    def sample(
        self,
        batch_size: int,
        horizon: int,
        rng: np.random.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample a batch of contiguous length-(horizon+1) chunks."""
        if rng is None:
            rng = np.random.default_rng()

        with self.lock:
            cur_total = int(self.total_steps.value)
            cap = self.spec.capacity
            filled = min(cur_total, cap)
            max_start = filled - horizon - 1
            if max_start <= 0:
                raise RuntimeError("Replay buffer does not have enough data yet.")

            ep_ids = self.arrays["episode_ids"]
            write_ptr = cur_total % cap
            safety_margin = horizon + 16 if cap > (horizon + 32) else 0

            valid_starts: list[np.ndarray] = []
            collected = 0
            attempts = 0
            while collected < batch_size and attempts < 60:
                attempts += 1
                cand = rng.integers(0, max_start, size=batch_size * 2)
                if cur_total >= cap and safety_margin > 0:
                    dist_to_head = (cand - write_ptr) % cap
                    ok_head = (dist_to_head > safety_margin) & (dist_to_head < (cap - safety_margin))
                else:
                    ok_head = np.ones_like(cand, dtype=bool)

                start_ep = ep_ids[cand]
                end_ep = ep_ids[cand + horizon]
                ok = ok_head & (start_ep > 0) & (start_ep == end_ep)
                good = cand[ok]
                if len(good) > 0:
                    valid_starts.append(good)
                    collected += len(good)

            if collected < batch_size:
                raise RuntimeError(f"Could not find {batch_size} valid chunks (found {collected}).")

            starts = np.concatenate(valid_starts)[:batch_size]
            offsets_obs = np.arange(horizon + 1, dtype=np.int64)[None, :]  # [1, H+1]
            offsets_act = np.arange(horizon, dtype=np.int64)[None, :]      # [1, H]
            idx_obs = starts[:, None] + offsets_obs  # [B, H+1]
            idx_act = starts[:, None] + offsets_act  # [B, H]

            batch: dict[str, torch.Tensor] = {
                "obs_state": torch.from_numpy(self.arrays["states"][idx_obs].copy()),
                "obs_proprio": torch.from_numpy(self.arrays["proprios"][idx_obs].copy()),
                "actions": torch.from_numpy(self.arrays["actions"][idx_act].copy()),
                "rewards": torch.from_numpy(self.arrays["rewards"][idx_act].copy()),
                "dones": torch.from_numpy(self.arrays["dones"][idx_act].copy()),
                "poses": torch.from_numpy(self.arrays["poses"][idx_obs].copy()),
                "task": torch.from_numpy(self.arrays["tasks"][starts].copy()),
            }
            if self.spec.store_images:
                batch["obs_image"] = torch.from_numpy(self.arrays["images"][idx_obs].copy())
        return batch

    def close(self) -> None:
        for shm in self._shms.values():
            try:
                shm.close()
            except Exception:
                pass

    def unlink(self) -> None:
        self.close()
        if self.create:
            for shm in self._shms.values():
                try:
                    shm.unlink()
                except Exception:
                    pass
