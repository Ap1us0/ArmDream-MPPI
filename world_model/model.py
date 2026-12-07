"""Hybrid TD-MPC2 Latent World Model with Detached Visual Dream Decoder & 3D Pose Probe.

Key architectural properties:
1. Core control & dynamics follow TD-MPC2 (SimNorm latent space, multi-step temporal
   consistency, Two-Hot distributional reward & Q-ensemble, Policy prior).
2. Auxiliary Visual Decoder and Pose Probe receive stop_gradient(z), so pixel
   reconstruction loss NEVER corrupts the control-relevant dynamics representation,
   while still enabling crisp real-time "Robot's Dream" future video decoding and
   zero-shot test-time virtual obstacle / goal cost shaping in MPPI.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    BatchedEnsembleMLP,
    NormedLinear,
    RandomShiftAug,
    SimNorm,
    init_weights,
    mlp,
    squash_gaussian_log_prob,
    two_hot_inv,
)


@dataclass
class WorldModelConfig:
    obs_mode: str = "state"  # "state" or "vision"
    state_dim: int = 24
    proprio_dim: int = 10
    image_size: int = 64
    image_channels: int = 3
    action_dim: int = 3
    pose_probe_dim: int = 7  # [obj_x, obj_y, obj_cos_yaw, obj_sin_yaw, ee_x, ee_y, ee_z]
    num_tasks: int = 1
    task_dim: int = 32
    latent_dim: int = 256
    mlp_dim: int = 384
    num_q: int = 5
    num_bins: int = 101
    vmin: float = -10.0
    vmax: float = 10.0
    simnorm_dim: int = 8
    dropout: float = 0.01
    log_std_min: float = -2.5
    log_std_max: float = 1.5
    use_visual_decoder: bool = True
    use_pose_probe: bool = True
    shift_pad: int = 4
    camera_name: str = "iso_cam"


class VisualEncoder(nn.Module):
    """Compact ConvNet for 64x64 RGB -> feature vector."""

    def __init__(self, in_channels: int = 3, out_dim: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.Mish(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.Mish(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.Mish(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.Mish(inplace=True),
            nn.Flatten(),
        )
        self.proj = NormedLinear(256 * 4 * 4, out_dim)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: [B, C, 64, 64] float in [0, 1]
        return self.proj(self.conv(img - 0.5))


class VisualDreamDecoder(nn.Module):
    """Detached Transposed-Conv Decoder: sg(z_t) -> 64x64 RGB image in [0, 1]."""

    def __init__(self, latent_dim: int = 256, out_channels: int = 3):
        super().__init__()
        self.fc = nn.Sequential(
            NormedLinear(latent_dim, 512),
            NormedLinear(512, 256 * 4 * 4),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 128),
            nn.Mish(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 64),
            nn.Mish(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.GroupNorm(4, 32),
            nn.Mish(inplace=True),
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1),  # 64x64
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(-1, 256, 4, 4)
        return self.deconv(x)


class WorldModel(nn.Module):
    """Complete Hybrid TD-MPC2 Latent World Model."""

    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        self.aug = RandomShiftAug(pad=cfg.shift_pad)

        task_embed_dim = cfg.task_dim if cfg.num_tasks > 1 else 0
        self.task_emb = nn.Embedding(cfg.num_tasks, cfg.task_dim) if cfg.num_tasks > 1 else None

        # --- Encoder ---
        if cfg.obs_mode == "state":
            self.state_enc = mlp(
                cfg.state_dim + task_embed_dim,
                [cfg.mlp_dim, cfg.mlp_dim],
                cfg.latent_dim,
                act=SimNorm(cfg.simnorm_dim),
            )
            self.vis_enc = None
            self.fuse_enc = None
        elif cfg.obs_mode == "vision":
            self.state_enc = None
            self.vis_enc = VisualEncoder(cfg.image_channels, out_dim=256)
            self.fuse_enc = mlp(
                256 + cfg.proprio_dim + task_embed_dim,
                [cfg.mlp_dim],
                cfg.latent_dim,
                act=SimNorm(cfg.simnorm_dim),
            )
        else:
            raise ValueError(f"Unsupported obs_mode: {cfg.obs_mode}")

        # --- Latent Dynamics d(z, a, task) -> z' ---
        self.dynamics = mlp(
            cfg.latent_dim + cfg.action_dim + task_embed_dim,
            [cfg.mlp_dim, cfg.mlp_dim],
            cfg.latent_dim,
            act=SimNorm(cfg.simnorm_dim),
        )

        # --- Reward Predictor R(z, a, task) -> two-hot logits ---
        self.reward_head = mlp(
            cfg.latent_dim + cfg.action_dim + task_embed_dim,
            [cfg.mlp_dim, cfg.mlp_dim],
            max(cfg.num_bins, 1),
        )

        # --- Policy Prior pi(z, task) -> (mean, log_std) ---
        self.policy_head = mlp(
            cfg.latent_dim + task_embed_dim,
            [cfg.mlp_dim, cfg.mlp_dim],
            2 * cfg.action_dim,
        )

        # --- Multi-Q Ensemble Q_k(z, a, task) -> two-hot logits (fused bmm) ---
        self.qs = BatchedEnsembleMLP(
            num_ensemble=cfg.num_q,
            in_dim=cfg.latent_dim + cfg.action_dim + task_embed_dim,
            hidden_dim=cfg.mlp_dim,
            out_dim=max(cfg.num_bins, 1),
            dropout=cfg.dropout,
        )

        # --- Detached Auxiliary Heads (Stop-Gradient) ---
        # VisualDreamDecoder always reconstructs the latest 3-channel RGB frame
        self.decoder = (
            VisualDreamDecoder(cfg.latent_dim, out_channels=3)
            if (cfg.obs_mode == "vision" and cfg.use_visual_decoder)
            else None
        )
        self.pose_probe = (
            mlp(cfg.latent_dim, [256, 128], cfg.pose_probe_dim)
            if cfg.use_pose_probe
            else None
        )

        self.apply(init_weights)
        # Zero-init reward & Q final layers for stable early TD targets (TD-MPC2 trick)
        nn.init.zeros_(self.reward_head[-1].weight)
        nn.init.zeros_(self.qs.w3)
        nn.init.zeros_(self.qs.b3)

    def _concat_task(self, x: torch.Tensor, task: torch.Tensor | None) -> torch.Tensor:
        if self.task_emb is None:
            return x
        if task is None:
            task = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        t_emb = self.task_emb(task.long())
        return torch.cat([x, t_emb], dim=-1)

    def encode(
        self,
        obs_state: torch.Tensor | None = None,
        obs_image: torch.Tensor | None = None,
        obs_proprio: torch.Tensor | None = None,
        task: torch.Tensor | None = None,
        augment: bool = False,
    ) -> torch.Tensor:
        if self.cfg.obs_mode == "state":
            assert obs_state is not None
            x = self._concat_task(obs_state, task)
            return self.state_enc(x)
        else:
            assert obs_image is not None and obs_proprio is not None
            img = obs_image
            if img.dtype == torch.uint8:
                img = img.float() / 255.0
            if augment:
                img = self.aug(img)
            vis_feat = self.vis_enc(img)
            x = torch.cat([vis_feat, obs_proprio], dim=-1)
            x = self._concat_task(x, task)
            return self.fuse_enc(x)

    def next_latent(self, z: torch.Tensor, a: torch.Tensor, task: torch.Tensor | None = None) -> torch.Tensor:
        x = torch.cat([z, a], dim=-1)
        x = self._concat_task(x, task)
        return self.dynamics(x)

    def reward_logits(self, z: torch.Tensor, a: torch.Tensor, task: torch.Tensor | None = None) -> torch.Tensor:
        x = torch.cat([z, a], dim=-1)
        x = self._concat_task(x, task)
        return self.reward_head(x)

    def reward(self, z: torch.Tensor, a: torch.Tensor, task: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.reward_logits(z, a, task)
        return two_hot_inv(logits, self.cfg.num_bins, self.cfg.vmin, self.cfg.vmax)

    def pi(
        self,
        z: torch.Tensor,
        task: torch.Tensor | None = None,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action from policy prior; returns (action, log_prob, mean_action)."""
        x = self._concat_task(z, task)
        mean, log_std = self.policy_head(x).chunk(2, dim=-1)
        log_std = self.cfg.log_std_min + 0.5 * (self.cfg.log_std_max - self.cfg.log_std_min) * (
            torch.tanh(log_std) + 1.0
        )
        if deterministic:
            action = torch.tanh(mean)
            log_prob = torch.zeros(z.shape[0], 1, device=z.device, dtype=z.dtype)
            return action, log_prob, action
        eps = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        action, log_prob = squash_gaussian_log_prob(mean, log_std, eps)
        return action, log_prob, torch.tanh(mean)

    def q_logits(self, z: torch.Tensor, a: torch.Tensor, task: torch.Tensor | None = None) -> torch.Tensor:
        """Returns Q logits of shape [num_q, B, num_bins]."""
        x = torch.cat([z, a], dim=-1)
        x = self._concat_task(x, task)
        return self.qs(x)

    def q_value(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        task: torch.Tensor | None = None,
        mode: str = "min2",
    ) -> torch.Tensor:
        """Evaluate scalar Q-values across ensemble.

        mode:
          - 'min2': min of 2 randomly subsampled Qs (for TD target / policy update)
          - 'avg': mean of all Qs (for MPPI planning value estimation)
          - 'min': min across all Qs
        """
        logits = self.q_logits(z, a, task)  # [num_q, B, num_bins]
        num_q, bsz, nbins = logits.shape
        vals = two_hot_inv(logits.reshape(num_q * bsz, nbins), self.cfg.num_bins, self.cfg.vmin, self.cfg.vmax)
        vals = vals.view(num_q, bsz)
        if mode == "avg":
            return vals.mean(dim=0)
        if mode == "min":
            return vals.min(dim=0).values
        if mode == "min2":
            idx = torch.randperm(num_q, device=z.device)[:2]
            return vals[idx].min(dim=0).values
        raise ValueError(f"Unknown Q mode: {mode}")

    def decode_image(self, z: torch.Tensor, detach: bool = True) -> torch.Tensor | None:
        if self.decoder is None:
            return None
        return self.decoder(z.detach() if detach else z)

    def predict_pose(self, z: torch.Tensor, detach: bool = True) -> torch.Tensor | None:
        if self.pose_probe is None:
            return None
        return self.pose_probe(z.detach() if detach else z)
