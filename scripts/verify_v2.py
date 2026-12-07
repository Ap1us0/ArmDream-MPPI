"""Quick verification of v2 upgrades: 3-frame stacking, heuristic demos, stop_grad vs joint_grad."""

from __future__ import annotations

from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.panda_tasks import TASK_LIST
from envs.demo_script import collect_warmstart_demos
from engine.shm_buffer import BufferSpec, SharedReplayBuffer
from world_model.model import WorldModel, WorldModelConfig
from world_model.trainer import TrainerConfig, WorldModelTrainer


def main() -> None:
    buf = SharedReplayBuffer(BufferSpec(capacity=5000, image_channels=9, store_images=True), create=True)
    try:
        for t in TASK_LIST:
            st = collect_warmstart_demos(buf, [t], episodes_per_task=4, obs_mode="vision", frame_stack=3)
            print(f"Heuristic {t:14s}: Ret={st['demo_return']:6.1f} Succ={st['demo_success']*100:5.1f}%")

        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        for detach in (True, False):
            m = WorldModel(WorldModelConfig(obs_mode="vision", image_channels=9)).to(dev)
            tr = WorldModelTrainer(m, TrainerConfig(detach_decoder=detach, use_amp=True), device=dev)
            b = buf.sample(16, 5)
            s = tr.update(b)
            print(
                f"detach_decoder={str(detach):5s}: wm={s['wm_loss']:.3f} "
                f"dec={s['decoder_loss']:.4f} pose={s['pose_loss']:.4f}"
            )
        print("V2 VERIFICATION PASSED!")
    finally:
        buf.unlink()


if __name__ == "__main__":
    main()
