"""TD-MPC2 World Model + Detached Visual Decoder & Pose Probe Trainer.

Designed for NVIDIA RTX 2080 Ti (Turing):
- Uses FP16 AMP (never BF16) + GradScaler for ~2x throughput and <8.5 GB VRAM.
- EMA target network for stable temporal consistency & bootstrapped TD targets.
- Running Q-scale normalization for stable policy gradient scaling.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import soft_ce
from .model import WorldModel


@dataclass
class TrainerConfig:
    lr: float = 3e-4
    enc_lr_scale: float = 0.3
    decoder_lr: float = 5e-4
    grad_clip_norm: float = 20.0
    discount: float = 0.99
    rho: float = 0.5  # multi-step exponential decay factor
    consistency_coef: float = 20.0
    reward_coef: float = 0.1
    value_coef: float = 0.1
    entropy_coef: float = 1e-4
    decoder_coef: float = 1.0
    pose_coef: float = 1.0
    detach_decoder: bool = True  # False = joint-gradient ablation (Dreamer-style)
    tau: float = 0.01  # EMA rate
    use_amp: bool = True  # FP16 AMP on RTX 2080 Ti


class RunningScale:
    """TD-MPC2 running percentile scale for normalizing Q values in policy loss."""

    def __init__(self, device: torch.device, tau: float = 0.01):
        self.value = torch.tensor(1.0, device=device, dtype=torch.float32)
        self.tau = tau

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().float().reshape(-1)
        if flat.numel() < 4:
            return
        q95 = torch.quantile(flat, 0.95)
        q05 = torch.quantile(flat, 0.05)
        scale = torch.clamp(q95 - q05, min=1.0)
        self.value.mul_(1.0 - self.tau).add_(self.tau * scale)


class WorldModelTrainer:
    """Encapsulates model, EMA target, optimizers, and one gradient update step."""

    def __init__(self, model: WorldModel, cfg: TrainerConfig, device: torch.device):
        self.model = model.to(device)
        self.target = copy.deepcopy(model).to(device)
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.cfg = cfg
        self.device = device
        self.scale = RunningScale(device)

        # Split parameter groups: encoder (lower lr), world model core, policy, detached aux
        enc_params = []
        core_params = []
        pi_params = []
        aux_params = []

        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(("state_enc", "vis_enc", "fuse_enc")):
                enc_params.append(p)
            elif name.startswith("policy_head"):
                pi_params.append(p)
            elif name.startswith("decoder") and not cfg.detach_decoder:
                # Joint-gradient ablation: decoder trains jointly with WM encoder & dynamics
                core_params.append(p)
            elif name.startswith(("decoder", "pose_probe")):
                aux_params.append(p)
            else:
                core_params.append(p)

        self.wm_opt = torch.optim.Adam(
            [
                {"params": enc_params, "lr": cfg.lr * cfg.enc_lr_scale},
                {"params": core_params, "lr": cfg.lr},
            ],
            capturable=False,
        )
        self.pi_opt = torch.optim.Adam(pi_params, lr=cfg.lr)
        self.aux_opt = torch.optim.Adam(aux_params, lr=cfg.decoder_lr) if aux_params else None

        self.amp_enabled = cfg.use_amp and (device.type == "cuda")
        self.scaler_wm = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.scaler_pi = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.scaler_aux = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

    @torch.no_grad()
    def _update_target(self) -> None:
        tau = self.cfg.tau
        src = [p.data for p in self.model.parameters()]
        dst = [tp.data for tp in self.target.parameters()]
        torch._foreach_lerp_(dst, src, tau)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Run one TD-MPC2 + Detached Aux update on a sequence batch.

        Expected batch shapes (B = batch_size, H = horizon):
          - obs_state: [B, H+1, state_dim] (if state mode)
          - obs_image: [B, H+1, C, 64, 64] uint8 or float (if vision mode)
          - obs_proprio: [B, H+1, proprio_dim] (if vision mode)
          - actions: [B, H, A]
          - rewards: [B, H]
          - dones: [B, H]
          - poses: [B, H+1, P] (optional, for PoseProbe)
          - task: [B] (optional)
        """
        self.model.train()
        actions = batch["actions"].to(self.device, non_blocking=True)
        rewards = batch["rewards"].to(self.device, non_blocking=True)
        dones = batch["dones"].to(self.device, non_blocking=True)
        task = batch.get("task")
        if task is not None:
            task = task.to(self.device, non_blocking=True)

        bsz, horizon, _ = actions.shape
        is_vision = self.model.cfg.obs_mode == "vision"

        if is_vision:
            obs_image = batch["obs_image"].to(self.device, non_blocking=True)
            obs_proprio = batch["obs_proprio"].to(self.device, non_blocking=True)
            obs_state = None
        else:
            obs_state = batch["obs_state"].to(self.device, non_blocking=True)
            obs_image = None
            obs_proprio = None

        poses = batch.get("poses")
        if poses is not None:
            poses = poses.to(self.device, non_blocking=True)

        # --- 1. Compute targets under no_grad using EMA target network ---
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
            next_zs = []
            td_targets = []
            for t in range(horizon):
                if is_vision:
                    z_next = self.target.encode(
                        obs_image=obs_image[:, t + 1],
                        obs_proprio=obs_proprio[:, t + 1],
                        task=task,
                        augment=True,
                    )
                else:
                    z_next = self.target.encode(obs_state=obs_state[:, t + 1], task=task)
                a_next, _, _ = self.model.pi(z_next, task=task, deterministic=False)
                q_next = self.target.q_value(z_next, a_next, task=task, mode="min2")
                td_y = rewards[:, t] + self.cfg.discount * (1.0 - dones[:, t]) * q_next
                next_zs.append(z_next)
                td_targets.append(td_y)

        # --- 2. World Model (Encoder + Dynamics + Reward + Q-Ensemble) update ---
        self.wm_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
            if is_vision:
                z = self.model.encode(
                    obs_image=obs_image[:, 0],
                    obs_proprio=obs_proprio[:, 0],
                    task=task,
                    augment=True,
                )
            else:
                z = self.model.encode(obs_state=obs_state[:, 0], task=task)

            zs_rollout = [z]
            consistency_loss = torch.tensor(0.0, device=self.device)
            reward_loss = torch.tensor(0.0, device=self.device)
            value_loss = torch.tensor(0.0, device=self.device)

            rho_t = 1.0
            for t in range(horizon):
                a_t = actions[:, t]
                r_logits = self.model.reward_logits(z, a_t, task=task)
                q_logits = self.model.q_logits(z, a_t, task=task)  # [num_q, B, num_bins]
                z_pred = self.model.next_latent(z, a_t, task=task)

                c_loss = F.mse_loss(z_pred.float(), next_zs[t].float())
                r_loss = soft_ce(
                    r_logits,
                    rewards[:, t],
                    self.model.cfg.num_bins,
                    self.model.cfg.vmin,
                    self.model.cfg.vmax,
                ).mean()

                # Vectorized soft_ce across all num_q ensemble members at once
                num_q, b_, nbins = q_logits.shape
                td_exp = td_targets[t].unsqueeze(0).expand(num_q, b_).reshape(num_q * b_)
                q_loss_t = soft_ce(
                    q_logits.reshape(num_q * b_, nbins),
                    td_exp,
                    self.model.cfg.num_bins,
                    self.model.cfg.vmin,
                    self.model.cfg.vmax,
                ).mean()

                consistency_loss = consistency_loss + rho_t * c_loss
                reward_loss = reward_loss + rho_t * r_loss
                value_loss = value_loss + rho_t * q_loss_t

                z = z_pred
                zs_rollout.append(z)
                rho_t *= self.cfg.rho

            wm_loss = (
                self.cfg.consistency_coef * consistency_loss
                + self.cfg.reward_coef * reward_loss
                + self.cfg.value_coef * value_loss
            ) / horizon

            joint_dec_loss_val = 0.0
            if (not self.cfg.detach_decoder) and (self.model.decoder is not None) and (obs_image is not None):
                t_fut = int(torch.randint(1, horizon + 1, (1,)).item())
                jd_loss = torch.tensor(0.0, device=self.device)
                for t_idx in (0, t_fut):
                    pred_img = self.model.decode_image(zs_rollout[t_idx], detach=False)
                    tgt_img = obs_image[:, t_idx, -3:]
                    if tgt_img.dtype == torch.uint8:
                        tgt_img = tgt_img.float() / 255.0
                    jd_loss = jd_loss + F.l1_loss(pred_img.float(), tgt_img.float()) + 0.5 * F.mse_loss(
                        pred_img.float(), tgt_img.float()
                    )
                jd_loss = jd_loss * 0.5
                wm_loss = wm_loss + self.cfg.decoder_coef * jd_loss
                joint_dec_loss_val = float(jd_loss.item())

        self.scaler_wm.scale(wm_loss).backward()
        self.scaler_wm.unscale_(self.wm_opt)
        wm_grad_norm = nn.utils.clip_grad_norm_(
            [p for g in self.wm_opt.param_groups for p in g["params"]],
            self.cfg.grad_clip_norm,
        )
        self.scaler_wm.step(self.wm_opt)
        self.scaler_wm.update()

        # --- 3. Policy Prior update (on detached rolled-out latents) ---
        self.pi_opt.zero_grad(set_to_none=True)
        # Freeze Q params during policy backward
        for p in self.model.qs.parameters():
            p.requires_grad_(False)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
            pi_loss = torch.tensor(0.0, device=self.device)
            ent_total = torch.tensor(0.0, device=self.device)
            rho_t = 1.0
            for t in range(horizon):
                z_det = zs_rollout[t].detach()
                a_pi, log_prob, _ = self.model.pi(z_det, task=task, deterministic=False)
                q_pi = self.model.q_value(z_det, a_pi, task=task, mode="avg")
                if t == 0:
                    self.scale.update(q_pi)
                q_scaled = q_pi / self.scale.value
                ent = -log_prob.squeeze(-1)
                pi_loss = pi_loss + rho_t * (-q_scaled - self.cfg.entropy_coef * ent).mean()
                ent_total = ent_total + ent.mean()
                rho_t *= self.cfg.rho
            pi_loss = pi_loss / horizon

        self.scaler_pi.scale(pi_loss).backward()
        self.scaler_pi.unscale_(self.pi_opt)
        nn.utils.clip_grad_norm_(self.model.policy_head.parameters(), self.cfg.grad_clip_norm)
        self.scaler_pi.step(self.pi_opt)
        self.scaler_pi.update()

        for p in self.model.qs.parameters():
            p.requires_grad_(True)

        # --- 4. Detached Auxiliary Decoder & Pose Probe update (stop_gradient!) ---
        dec_loss_val = joint_dec_loss_val
        pose_loss_val = 0.0
        if self.aux_opt is not None:
            self.aux_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
                aux_loss = torch.tensor(0.0, device=self.device)
                # Train on both t=0 (encoded) and t=1..H (imagined) so dream frames stay sharp!
                if self.cfg.detach_decoder and self.model.decoder is not None and obs_image is not None:
                    d_loss = torch.tensor(0.0, device=self.device)
                    # Subsample 2 timesteps (t=0 and a random future t in 1..H) for speed
                    t_fut = int(torch.randint(1, horizon + 1, (1,)).item())
                    for t_idx in (0, t_fut):
                        pred_img = self.model.decode_image(zs_rollout[t_idx], detach=True)
                        tgt_img = obs_image[:, t_idx, -3:]
                        if tgt_img.dtype == torch.uint8:
                            tgt_img = tgt_img.float() / 255.0
                        d_loss = d_loss + F.l1_loss(pred_img.float(), tgt_img.float()) + 0.5 * F.mse_loss(
                            pred_img.float(), tgt_img.float()
                        )
                    d_loss = d_loss * 0.5
                    aux_loss = aux_loss + self.cfg.decoder_coef * d_loss
                    dec_loss_val = float(d_loss.item())

                if self.model.pose_probe is not None and poses is not None:
                    p_loss = torch.tensor(0.0, device=self.device)
                    for t_idx in range(horizon + 1):
                        pred_p = self.model.predict_pose(zs_rollout[t_idx], detach=True)
                        p_loss = p_loss + F.mse_loss(pred_p.float(), poses[:, t_idx].float())
                    p_loss = p_loss / (horizon + 1)
                    aux_loss = aux_loss + self.cfg.pose_coef * p_loss
                    pose_loss_val = float(p_loss.item())

            if aux_loss.requires_grad:
                self.scaler_aux.scale(aux_loss).backward()
                self.scaler_aux.unscale_(self.aux_opt)
                nn.utils.clip_grad_norm_(
                    [p for g in self.aux_opt.param_groups for p in g["params"]],
                    self.cfg.grad_clip_norm,
                )
                self.scaler_aux.step(self.aux_opt)
                self.scaler_aux.update()

        # --- 5. EMA target update ---
        self._update_target()

        return {
            "wm_loss": float(wm_loss.item()),
            "consistency_loss": float((consistency_loss / horizon).item()),
            "reward_loss": float((reward_loss / horizon).item()),
            "value_loss": float((value_loss / horizon).item()),
            "pi_loss": float(pi_loss.item()),
            "entropy": float((ent_total / horizon).item()),
            "decoder_loss": dec_loss_val,
            "pose_loss": pose_loss_val,
            "q_scale": float(self.scale.value.item()),
            "grad_norm": float(wm_grad_norm.item()) if torch.isfinite(wm_grad_norm) else 0.0,
        }
