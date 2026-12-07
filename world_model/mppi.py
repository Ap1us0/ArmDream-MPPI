"""GPU-Batched MPPI Planner in Latent Space with Zero-Shot Test-Time Constraints.

Supports:
- Planning simultaneously for B parallel environments on GPU 0.
- Warm-starting from previous step's shifted mean action sequence.
- Policy-prior seeded trajectories + Gaussian exploration samples.
- Zero-shot test-time virtual keep-out zone and custom goal cost shaping via PoseProbe.
- Exporting Top-K imagined latent trajectories, rewards, and decoded "Dream" frames
  for real-time visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch

from .model import WorldModel


@dataclass
class MPPIConfig:
    horizon: int = 5
    num_samples: int = 256
    num_pi_trajs: int = 24
    num_elites: int = 32
    iterations: int = 6
    temperature: float = 0.5
    min_std: float = 0.05
    max_std: float = 1.5
    discount: float = 0.99
    momentum: float = 0.1
    smoothness_coef: float = 0.08  # Penalizes action jerk for buttery-smooth Panda motion
    use_terminal_q: bool = True    # Toggle for MPPI attribution diagnosis


class MPPIPlanner:
    """Batched latent-space MPPI planner for TD-MPC2 WorldModel."""

    def __init__(self, cfg: MPPIConfig, action_dim: int, device: torch.device):
        self.cfg = cfg
        self.action_dim = action_dim
        self.device = device
        self._prev_mean: torch.Tensor | None = None  # [B, H, A]
        self._prev_action: torch.Tensor | None = None  # [B, A]

    def reset(self, env_mask: torch.Tensor | None = None) -> None:
        """Reset warm-start buffer for all envs or selected done envs."""
        if env_mask is None:
            self._prev_mean = None
            self._prev_action = None
            return
        mask = env_mask.to(self.device).bool()
        if self._prev_mean is not None and mask.shape[0] == self._prev_mean.shape[0]:
            self._prev_mean[mask] = 0.0
        if self._prev_action is not None and mask.shape[0] == self._prev_action.shape[0]:
            self._prev_action[mask] = 0.0

    @torch.no_grad()
    def _estimate_value(
        self,
        model: WorldModel,
        z0: torch.Tensor,
        actions: torch.Tensor,
        task: torch.Tensor | None = None,
        virtual_obstacle: tuple[float, float, float, float] | None = None,
        custom_goal: tuple[float, float, float] | None = None,
        return_rollout: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Roll out trajectories in latent space and return total discounted return.

        Args:
            z0: [B, N, Z] initial latent state tiled over N candidate trajectories.
            actions: [B, N, H, A] candidate action sequences.
            task: [B] optional task indices.
            virtual_obstacle: optional (ox, oy, radius, weight) keep-out zone penalty.
            custom_goal: optional (gx, gy, weight) zero-shot test-time target override.
        """
        bsz, num_traj, horizon, act_dim = actions.shape
        z = z0.reshape(bsz * num_traj, -1)
        t_rep = None
        if task is not None:
            t_rep = task.unsqueeze(1).expand(bsz, num_traj).reshape(bsz * num_traj)

        total_return = torch.zeros(bsz * num_traj, device=z.device, dtype=torch.float32)
        discount = 1.0

        latents_list = []
        rewards_list = []
        poses_list = []

        need_pose = (virtual_obstacle is not None) or (custom_goal is not None) or return_rollout
        prev_goal_dist: torch.Tensor | None = None
        if custom_goal is not None and model.pose_probe is not None:
            gx, gy, _ = custom_goal
            goal_xy_init = torch.tensor([gx, gy], device=z.device, dtype=torch.float32)
            p0 = model.predict_pose(z, detach=True).float()
            prev_goal_dist = torch.norm(p0[:, :2] - goal_xy_init, dim=-1)

        last_pose_h: torch.Tensor | None = None
        for h in range(horizon):
            a_h = actions[:, :, h, :].reshape(bsz * num_traj, act_dim)
            r_h = model.reward(z, a_h, t_rep).float()
            z = model.next_latent(z, a_h, t_rep)

            # When redirecting to a Zero-Shot custom goal, replace old-task reward with PoseProbe potential
            step_r = torch.zeros_like(r_h) if (custom_goal is not None and model.pose_probe is not None) else r_h
            if need_pose and model.pose_probe is not None:
                pose_h = model.predict_pose(z, detach=True).float()
                last_pose_h = pose_h
                if return_rollout:
                    poses_list.append(pose_h.view(bsz, num_traj, -1))
                if virtual_obstacle is not None:
                    ox, oy, rad, weight = virtual_obstacle
                    obs_xy = torch.tensor([ox, oy], device=z.device, dtype=torch.float32)
                    dist = torch.norm(pose_h[:, :2] - obs_xy, dim=-1)
                    # Add 1.5 cm safety margin around virtual obstacle
                    penetration = torch.clamp((rad + 0.015) - dist, min=0.0)
                    step_r = step_r - weight * penetration * 10.0
                if custom_goal is not None:
                    gx, gy, gweight = custom_goal
                    goal_xy = torch.tensor([gx, gy], device=z.device, dtype=torch.float32)
                    dist_g = torch.norm(pose_h[:, :2] - goal_xy, dim=-1)
                    prog = (prev_goal_dist - dist_g) if prev_goal_dist is not None else torch.zeros_like(dist_g)
                    prev_goal_dist = dist_g
                    # Push object toward custom goal + guide EE pusher toward object
                    ee_obj_dist = torch.norm(pose_h[:, 4:6] - pose_h[:, :2], dim=-1)
                    step_r = (
                        step_r
                        + gweight * torch.exp(-5.0 * dist_g)
                        + 12.0 * prog
                        + 0.45 * torch.exp(-6.0 * ee_obj_dist)
                    )

            total_return = total_return + discount * step_r
            discount *= self.cfg.discount

            if return_rollout:
                latents_list.append(z.view(bsz, num_traj, -1))
                rewards_list.append(step_r.view(bsz, num_traj))

        # Terminal value estimate: use old-task Q only when NOT overriding goal zero-shot!
        if custom_goal is not None and last_pose_h is not None:
            gx, gy, gweight = custom_goal
            goal_xy = torch.tensor([gx, gy], device=z.device, dtype=torch.float32)
            dist_term = torch.norm(last_pose_h[:, :2] - goal_xy, dim=-1)
            total_return = total_return + discount * (3.0 * gweight * torch.exp(-5.0 * dist_term))
        elif self.cfg.use_terminal_q:
            a_term, _, _ = model.pi(z, t_rep, deterministic=True)
            q_term = model.q_value(z, a_term, t_rep, mode="avg").float()
            total_return = total_return + discount * q_term
        out_vals = total_return.view(bsz, num_traj)

        # Action smoothness penalty (penalize high-frequency jerk along planned horizon)
        if self.cfg.smoothness_coef > 0.0:
            jerk = torch.zeros_like(out_vals)
            if horizon > 1:
                diff = actions[:, :, 1:, :] - actions[:, :, :-1, :]
                jerk = jerk + diff.pow(2).sum(dim=(-1, -2)) / (horizon - 1)
            if self._prev_action is not None and self._prev_action.shape[0] == bsz:
                diff0 = actions[:, :, 0, :] - self._prev_action.unsqueeze(1)
                jerk = jerk + diff0.pow(2).sum(dim=-1)
            out_vals = out_vals - self.cfg.smoothness_coef * jerk

        info = None
        if return_rollout:
            info = {
                "latents": torch.stack(latents_list, dim=2),  # [B, N, H, Z]
                "rewards": torch.stack(rewards_list, dim=2),  # [B, N, H]
            }
            if poses_list:
                info["poses"] = torch.stack(poses_list, dim=2)  # [B, N, H, P]

        return out_vals, info

    @torch.no_grad()
    def plan(
        self,
        model: WorldModel,
        z0: torch.Tensor,
        task: torch.Tensor | None = None,
        eval_mode: bool = False,
        use_warm_start: bool = True,
        virtual_obstacle: tuple[float, float, float, float] | None = None,
        custom_goal: tuple[float, float, float] | None = None,
        return_diagnostics: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run batched MPPI planning from latent state z0 [B, Z].

        Returns:
            action: [B, A] selected action in [-1, 1].
            diag: optional dict with imagined trajectories, rewards, poses, dream frames.
        """
        bsz = z0.shape[0]
        h = self.cfg.horizon
        n_pi = self.cfg.num_pi_trajs
        n_samples = self.cfg.num_samples
        n_elites = min(self.cfg.num_elites, n_samples + n_pi)

        # 1. Generate policy prior trajectories [B, n_pi, H, A]
        pi_actions = None
        if n_pi > 0:
            z_pi = z0.unsqueeze(1).expand(bsz, n_pi, -1).reshape(bsz * n_pi, -1)
            t_pi = task.unsqueeze(1).expand(bsz, n_pi).reshape(bsz * n_pi) if task is not None else None
            pi_list = []
            for step in range(h):
                a_pi, _, _ = model.pi(
                    z_pi,
                    t_pi,
                    deterministic=(step == 0 and eval_mode),
                    generator=generator,
                )
                pi_list.append(a_pi.view(bsz, n_pi, self.action_dim))
                if step < h - 1:
                    z_pi = model.next_latent(z_pi, a_pi, t_pi)
            pi_actions = torch.stack(pi_list, dim=2)  # [B, n_pi, H, A]

        # 2. Initialize mean & std [B, H, A]
        mean = torch.zeros(bsz, h, self.action_dim, device=z0.device, dtype=torch.float32)
        std = torch.full((bsz, h, self.action_dim), self.cfg.max_std, device=z0.device, dtype=torch.float32)
        if use_warm_start and self._prev_mean is not None and self._prev_mean.shape[0] == bsz:
            mean[:, :-1] = self._prev_mean[:, 1:]

        # 3. MPPI refinement iterations
        z0_all = z0.unsqueeze(1).expand(bsz, n_samples + n_pi, -1)
        last_values = None
        last_actions = None

        for _ in range(self.cfg.iterations):
            noise = torch.randn(
                (bsz, n_samples, h, self.action_dim),
                device=z0.device,
                dtype=torch.float32,
                generator=generator,
            )
            sampled = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-1.0, 1.0)
            if pi_actions is not None:
                actions = torch.cat([pi_actions, sampled], dim=1)
            else:
                actions = sampled

            values, _ = self._estimate_value(
                model,
                z0_all,
                actions,
                task=task,
                virtual_obstacle=virtual_obstacle,
                custom_goal=custom_goal,
                return_rollout=False,
            )

            # Elite selection & softmax weighting
            elite_vals, elite_idx = torch.topk(values, k=n_elites, dim=1)  # [B, K]
            idx_exp = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, n_elites, h, self.action_dim)
            elite_actions = torch.gather(actions, dim=1, index=idx_exp)  # [B, K, H, A]

            max_v = elite_vals.max(dim=1, keepdim=True).values
            score = torch.exp(self.cfg.temperature * (elite_vals - max_v))
            weights = score / (score.sum(dim=1, keepdim=True) + 1e-8)  # [B, K]
            w_exp = weights.unsqueeze(-1).unsqueeze(-1)

            new_mean = (w_exp * elite_actions).sum(dim=1)
            new_std = torch.sqrt(((w_exp * (elite_actions - new_mean.unsqueeze(1)).pow(2)).sum(dim=1)).clamp(min=1e-6))

            mean = self.cfg.momentum * mean + (1.0 - self.cfg.momentum) * new_mean
            std = new_std.clamp(self.cfg.min_std, self.cfg.max_std)

            last_values = values
            last_actions = actions

        # Save warm-start
        if use_warm_start:
            self._prev_mean = mean.detach().clone()

        # Select final action: weighted sample from elites in training, best/mean in eval
        if eval_mode:
            best_idx = last_values.argmax(dim=1)  # [B]
            action = last_actions[torch.arange(bsz, device=z0.device), best_idx, 0]
        else:
            # Sample proportional to final elite weights
            elite_vals, elite_idx = torch.topk(last_values, k=n_elites, dim=1)
            max_v = elite_vals.max(dim=1, keepdim=True).values
            probs = torch.softmax(self.cfg.temperature * (elite_vals - max_v), dim=1)
            chosen_k = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
            chosen_traj = elite_idx[torch.arange(bsz, device=z0.device), chosen_k]
            action = last_actions[torch.arange(bsz, device=z0.device), chosen_traj, 0]
            act_noise = torch.randn(action.shape, device=action.device, dtype=action.dtype, generator=generator)
            action = (action + std[:, 0] * act_noise * 0.15).clamp(-1.0, 1.0)

        diag: dict[str, torch.Tensor] = {}
        if return_diagnostics and last_actions is not None and last_values is not None:
            # Roll out top-8 best + 4 worst trajectories for rich visualization
            top_k = min(8, last_values.shape[1])
            bot_k = min(4, last_values.shape[1])
            top_vals, top_idx = torch.topk(last_values, k=top_k, dim=1)
            bot_vals, bot_idx = torch.topk(last_values, k=bot_k, dim=1, largest=False)
            viz_idx = torch.cat([top_idx, bot_idx], dim=1)  # [B, top_k + bot_k]
            idx_exp = viz_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, top_k + bot_k, h, self.action_dim)
            viz_actions = torch.gather(last_actions, dim=1, index=idx_exp)
            z0_viz = z0.unsqueeze(1).expand(bsz, top_k + bot_k, -1)
            viz_vals, rollout = self._estimate_value(
                model,
                z0_viz,
                viz_actions,
                task=task,
                virtual_obstacle=virtual_obstacle,
                custom_goal=custom_goal,
                return_rollout=True,
            )
            diag["viz_values"] = viz_vals
            diag["top_k"] = torch.tensor(top_k, device=z0.device)
            if rollout is not None:
                diag.update(rollout)
            # Decode best trajectory's imagined future frames if visual decoder exists
            if model.decoder is not None and rollout is not None:
                best_latents = rollout["latents"][:, 0]  # [B, H, Z]
                b_, h_, z_ = best_latents.shape
                dream_frames = model.decode_image(best_latents.reshape(b_ * h_, z_), detach=True)
                if dream_frames is not None:
                    diag["dream_frames"] = dream_frames.view(b_, h_, *dream_frames.shape[1:])  # [B, H, C, 64, 64]

        final_act = action.clamp(-1.0, 1.0)
        if use_warm_start:
            self._prev_action = final_act.detach().clone()
        return final_act, diag
