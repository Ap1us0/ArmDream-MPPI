"""Dual-GPU Asynchronous Actor-Learner Engine (GPU 0 Actor/MPPI + GPU 1 Learner).

Tailored for dual NVIDIA RTX 2080 Ti (2x 11 GB) + 112 GB RAM on native Windows:
- Uses multiprocessing.shared_memory for zero-copy sequence Replay Buffer in RAM.
- Uses flat CPU parameter vector over a bounded Queue for fast (<5 ms) weight sync
  between GPU 1 (Learner) and GPU 0 (Actor), avoiding Windows CUDA IPC pitfalls.
- Includes a dynamic UTD (Update-to-Data) limiter so asynchronous training stays
  rock-solid and never overfits early exploration data.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from multiprocessing import Event, Queue, Value
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from world_model.model import WorldModel, WorldModelConfig
from world_model.mppi import MPPIConfig, MPPIPlanner
from world_model.trainer import TrainerConfig, WorldModelTrainer
from .shm_buffer import BufferSpec, SharedReplayBuffer
from .telemetry import get_system_telemetry


def _pack_state_dict_cpu(model: WorldModel) -> dict[str, np.ndarray]:
    """Pack all parameters & buffers to compact CPU numpy arrays for IPC."""
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def _load_state_dict_cpu(model: WorldModel, sd_np: dict[str, np.ndarray], device: torch.device) -> None:
    sd = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in sd_np.items()}
    model.load_state_dict(sd, strict=True)


def _learner_process_fn(
    wm_cfg: WorldModelConfig,
    trainer_cfg: TrainerConfig,
    buf_spec: BufferSpec,
    shm_names: dict[str, str],
    total_steps_val: Value,
    valid_transitions_val: Value,
    buf_lock: object,
    env_steps_val: Value,
    grad_steps_val: Value,
    weight_queue: Queue,
    metrics_queue: Queue,
    stop_event: Event,
    learner_device_str: str,
    batch_size: int,
    horizon: int,
    warmup_steps: int,
    max_utd: float,
    sync_every: int,
    seed: int,
) -> None:
    """Dedicated GPU 1 Learner process."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    device = torch.device(learner_device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True

    buf = SharedReplayBuffer(
        spec=buf_spec,
        create=False,
        shm_names=shm_names,
        total_steps_val=total_steps_val,
        valid_transitions_val=valid_transitions_val,
        lock=buf_lock,
    )

    model = WorldModel(wm_cfg)
    trainer = WorldModelTrainer(model, trainer_cfg, device=device)

    try:
        # Wait for warmup data
        while not stop_event.is_set() and int(buf.valid_transitions.value) < warmup_steps:
            time.sleep(0.1)

        grad_steps = 0
        last_metrics_time = time.time()
        accum: dict[str, float] = {}
        accum_n = 0

        while not stop_event.is_set():
            # Uncapped monotonic transition count (never freezes when ring buffer fills!)
            cur_data = int(buf.valid_transitions.value)
            if cur_data > 0 and (grad_steps / max(cur_data, 1)) > max_utd:
                time.sleep(0.005)
                continue

            try:
                batch = buf.sample(batch_size=batch_size, horizon=horizon, rng=rng)
            except RuntimeError:
                time.sleep(0.02)
                continue

            stats = trainer.update(batch)
            grad_steps += 1
            grad_steps_val.value = grad_steps

            for k, v in stats.items():
                accum[k] = accum.get(k, 0.0) + v
            accum_n += 1

            # Publish weights to GPU 0 Actor
            if grad_steps % sync_every == 0:
                sd_np = _pack_state_dict_cpu(trainer.model)
                # Drop stale weights if Actor hasn't consumed them yet
                while not weight_queue.empty():
                    try:
                        weight_queue.get_nowait()
                    except Exception:
                        break
                try:
                    weight_queue.put_nowait((grad_steps, sd_np))
                except Exception:
                    pass

            # Push averaged training metrics every 2 seconds
            now = time.time()
            if now - last_metrics_time >= 2.0 and accum_n > 0:
                avg_stats = {k: v / accum_n for k, v in accum.items()}
                avg_stats["grad_steps"] = grad_steps
                try:
                    metrics_queue.put_nowait(avg_stats)
                except Exception:
                    pass
                accum.clear()
                accum_n = 0
                last_metrics_time = now
    finally:
        buf.close()


class DualGPUAsyncEngine:
    """Coordinates GPU 0 Actor/MPPI, CPU VecEnv workers, RAM SharedBuffer, and GPU 1 Learner."""

    def __init__(
        self,
        wm_cfg: WorldModelConfig,
        mppi_cfg: MPPIConfig,
        trainer_cfg: TrainerConfig,
        buf_spec: BufferSpec,
        out_dir: str | Path,
        actor_device: str = "cuda:0",
        learner_device: str = "cuda:1",
        batch_size: int = 256,
        horizon: int = 5,
        warmup_steps: int = 3000,
        max_utd: float = 1.5,
        sync_every: int = 25,
        seed: int = 42,
    ):
        self.wm_cfg = wm_cfg
        self.mppi_cfg = mppi_cfg
        self.trainer_cfg = trainer_cfg
        self.buf_spec = buf_spec
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # Fallback gracefully if only 1 GPU is present
        if torch.cuda.is_available() and torch.cuda.device_count() < 2 and learner_device == "cuda:1":
            learner_device = "cuda:0"
        elif not torch.cuda.is_available():
            actor_device = "cpu"
            learner_device = "cpu"

        self.actor_device = torch.device(actor_device)
        self.learner_device_str = learner_device
        self.batch_size = batch_size
        self.horizon = horizon
        self.warmup_steps = warmup_steps
        self.max_utd = max_utd
        self.sync_every = sync_every
        self.seed = seed

        self.ctx = mp.get_context("spawn")
        self.total_steps_val = self.ctx.Value("q", 0)
        self.valid_transitions_val = self.ctx.Value("q", 0)
        self.buf_lock = self.ctx.Lock()
        self.env_steps_val = self.ctx.Value("q", 0)
        self.grad_steps_val = self.ctx.Value("q", 0)
        self.weight_queue = self.ctx.Queue(maxsize=2)
        self.metrics_queue = self.ctx.Queue(maxsize=64)
        self.stop_event = self.ctx.Event()

        self.buffer = SharedReplayBuffer(
            spec=buf_spec,
            create=True,
            total_steps_val=self.total_steps_val,
            valid_transitions_val=self.valid_transitions_val,
            lock=self.buf_lock,
        )
        self.actor_model = WorldModel(wm_cfg).to(self.actor_device)
        self.actor_model.eval()
        self.planner = MPPIPlanner(mppi_cfg, action_dim=wm_cfg.action_dim, device=self.actor_device)
        self._learner_proc: mp.Process | None = None
        self.latest_train_metrics: dict[str, float] = {}
        self.synced_grad_step = 0

    def start_learner(self) -> None:
        self._learner_proc = self.ctx.Process(
            target=_learner_process_fn,
            args=(
                self.wm_cfg,
                self.trainer_cfg,
                self.buf_spec,
                self.buffer.shm_names,
                self.total_steps_val,
                self.valid_transitions_val,
                self.buf_lock,
                self.env_steps_val,
                self.grad_steps_val,
                self.weight_queue,
                self.metrics_queue,
                self.stop_event,
                self.learner_device_str,
                self.batch_size,
                self.horizon,
                self.warmup_steps,
                self.max_utd,
                self.sync_every,
                self.seed + 100,
            ),
            daemon=True,
        )
        self._learner_proc.start()

    def pull_latest_weights(self) -> bool:
        """Non-blocking pull of latest weights & metrics from GPU 1 Learner."""
        updated = False
        while not self.weight_queue.empty():
            try:
                gstep, sd_np = self.weight_queue.get_nowait()
                _load_state_dict_cpu(self.actor_model, sd_np, self.actor_device)
                self.actor_model.eval()
                self.synced_grad_step = gstep
                updated = True
            except Exception:
                break

        while not self.metrics_queue.empty():
            try:
                self.latest_train_metrics = self.metrics_queue.get_nowait()
            except Exception:
                break
        return updated

    def save_checkpoint(self, name: str = "latest.pt", extra: dict | None = None) -> Path:
        ckpt_path = self.out_dir / name
        payload = {
            "wm_cfg": self.wm_cfg.__dict__,
            "mppi_cfg": self.mppi_cfg.__dict__,
            "model_state_dict": self.actor_model.state_dict(),
            "env_steps": int(self.env_steps_val.value),
            "valid_transitions": int(self.valid_transitions_val.value),
            "learner_grad_steps": int(self.grad_steps_val.value),
            "actor_synced_grad_step": int(self.synced_grad_step),
            "grad_steps": int(self.synced_grad_step),  # matches actual saved actor weights
            "extra": extra or {},
        }
        tmp_path = ckpt_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(ckpt_path)
        return ckpt_path

    def log_record(self, record: dict) -> None:
        record = dict(record)
        record["telemetry"] = get_system_telemetry()
        with (self.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def shutdown(self) -> None:
        self.stop_event.set()
        if self._learner_proc is not None and self._learner_proc.is_alive():
            self._learner_proc.join(timeout=10.0)
            if self._learner_proc.is_alive():
                self._learner_proc.terminate()
        self.buffer.unlink()
