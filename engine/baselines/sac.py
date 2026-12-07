"""Model-Free SAC / DrQ-v2 Baseline for Apples-to-Apples Comparison vs World Model + MPPI."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from world_model.layers import RandomShiftAug, init_weights, mlp, squash_gaussian_log_prob
from world_model.model import VisualEncoder


@dataclass
class SACConfig:
    obs_mode: str = "state"  # "state" or "vision"
    state_dim: int = 24
    proprio_dim: int = 10
    image_channels: int = 3
    action_dim: int = 3
    hidden_dim: int = 384
    lr: float = 3e-4
    discount: float = 0.99
    tau: float = 0.005
    init_alpha: float = 0.1
    use_amp: bool = True


class SACAgent(nn.Module):
    """Native PyTorch SAC (state) / DrQ-v2-style SAC (vision) baseline."""

    def __init__(self, cfg: SACConfig, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.aug = RandomShiftAug(pad=4)

        if cfg.obs_mode == "vision":
            self.vis_enc = VisualEncoder(cfg.image_channels, out_dim=256)
            feat_dim = 256 + cfg.proprio_dim
        else:
            self.vis_enc = None
            feat_dim = cfg.state_dim

        self.actor = mlp(feat_dim, [cfg.hidden_dim, cfg.hidden_dim], 2 * cfg.action_dim)
        self.q1 = mlp(feat_dim + cfg.action_dim, [cfg.hidden_dim, cfg.hidden_dim], 1)
        self.q2 = mlp(feat_dim + cfg.action_dim, [cfg.hidden_dim, cfg.hidden_dim], 1)

        self.apply(init_weights)
        self.to(device)

        self.q1_target = copy.deepcopy(self.q1).to(device).eval()
        self.q2_target = copy.deepcopy(self.q2).to(device).eval()
        self.vis_enc_target = copy.deepcopy(self.vis_enc).to(device).eval() if self.vis_enc is not None else None
        for m in [self.q1_target, self.q2_target, self.vis_enc_target]:
            if m is not None:
                for p in m.parameters():
                    p.requires_grad_(False)

        self.log_alpha = torch.tensor(float(torch.log(torch.tensor(cfg.init_alpha))), device=device, requires_grad=True)
        self.target_entropy = -float(cfg.action_dim)

        q_params = list(self.q1.parameters()) + list(self.q2.parameters())
        if self.vis_enc is not None:
            q_params += list(self.vis_enc.parameters())
        self.q_opt = torch.optim.Adam(q_params, lr=cfg.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

        self.amp_enabled = cfg.use_amp and (device.type == "cuda")
        self.scaler_q = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.scaler_a = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

    def _encode(
        self,
        obs_state: torch.Tensor | None = None,
        obs_image: torch.Tensor | None = None,
        obs_proprio: torch.Tensor | None = None,
        use_target: bool = False,
        augment: bool = False,
    ) -> torch.Tensor:
        if self.cfg.obs_mode == "state":
            assert obs_state is not None
            return obs_state
        assert obs_image is not None and obs_proprio is not None
        img = obs_image.float() / 255.0 if obs_image.dtype == torch.uint8 else obs_image
        if augment:
            img = self.aug(img)
        enc = self.vis_enc_target if (use_target and self.vis_enc_target is not None) else self.vis_enc
        return torch.cat([enc(img), obs_proprio], dim=-1)

    def _sample_action(self, feat: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.actor(feat).chunk(2, dim=-1)
        log_std = -5.0 + 0.5 * (2.0 - (-5.0)) * (torch.tanh(log_std) + 1.0)
        if deterministic:
            return torch.tanh(mean), torch.zeros(feat.shape[0], 1, device=feat.device)
        eps = torch.randn_like(mean)
        return squash_gaussian_log_prob(mean, log_std, eps)

    @torch.no_grad()
    def act(
        self,
        obs_state: torch.Tensor | None = None,
        obs_image: torch.Tensor | None = None,
        obs_proprio: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        self.eval()
        feat = self._encode(obs_state, obs_image, obs_proprio, augment=False)
        action, _ = self._sample_action(feat, deterministic=deterministic)
        return action.clamp(-1.0, 1.0)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Update SAC using t=0 -> t=1 slice of a sequence batch."""
        self.train()
        a = batch["actions"][:, 0].to(self.device, non_blocking=True)
        r = batch["rewards"][:, 0:1].to(self.device, non_blocking=True)
        d = batch["dones"][:, 0:1].to(self.device, non_blocking=True)

        if self.cfg.obs_mode == "vision":
            s_img = batch["obs_image"][:, 0].to(self.device, non_blocking=True)
            sn_img = batch["obs_image"][:, 1].to(self.device, non_blocking=True)
            s_prop = batch["obs_proprio"][:, 0].to(self.device, non_blocking=True)
            sn_prop = batch["obs_proprio"][:, 1].to(self.device, non_blocking=True)
            s_state = sn_state = None
        else:
            s_state = batch["obs_state"][:, 0].to(self.device, non_blocking=True)
            sn_state = batch["obs_state"][:, 1].to(self.device, non_blocking=True)
            s_img = sn_img = s_prop = sn_prop = None

        alpha = self.log_alpha.exp().detach()

        # Critic update
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
            feat_next = self._encode(sn_state, sn_img, sn_prop, use_target=True, augment=True)
            a_next, logp_next = self._sample_action(feat_next, deterministic=False)
            q_next = torch.min(
                self.q1_target(torch.cat([feat_next, a_next], dim=-1)),
                self.q2_target(torch.cat([feat_next, a_next], dim=-1)),
            )
            target_q = r + self.cfg.discount * (1.0 - d) * (q_next - alpha * logp_next)

        self.q_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
            feat = self._encode(s_state, s_img, s_prop, use_target=False, augment=True)
            q1_val = self.q1(torch.cat([feat, a], dim=-1))
            q2_val = self.q2(torch.cat([feat, a], dim=-1))
            q_loss = F.mse_loss(q1_val.float(), target_q.float()) + F.mse_loss(q2_val.float(), target_q.float())

        self.scaler_q.scale(q_loss).backward()
        self.scaler_q.step(self.q_opt)
        self.scaler_q.update()

        # Actor update
        self.actor_opt.zero_grad(set_to_none=True)
        feat_det = feat.detach()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
            a_pi, logp_pi = self._sample_action(feat_det, deterministic=False)
            q_pi = torch.min(
                self.q1(torch.cat([feat_det, a_pi], dim=-1)),
                self.q2(torch.cat([feat_det, a_pi], dim=-1)),
            )
            actor_loss = (alpha * logp_pi - q_pi).mean()

        self.scaler_a.scale(actor_loss).backward()
        self.scaler_a.step(self.actor_opt)
        self.scaler_a.update()

        # Alpha update
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss = -(self.log_alpha * (logp_pi.detach() + self.target_entropy)).mean()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Soft target update
        with torch.no_grad():
            tau = self.cfg.tau
            for src, dst in [(self.q1, self.q1_target), (self.q2, self.q2_target), (self.vis_enc, self.vis_enc_target)]:
                if src is not None and dst is not None:
                    for p, tp in zip(src.parameters(), dst.parameters()):
                        tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        return {
            "q_loss": float(q_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.log_alpha.exp().item()),
        }
