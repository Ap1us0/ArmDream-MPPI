"""Core neural network building blocks and distributional math for TD-MPC2 World Model."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimNorm(nn.Module):
    """Simplicial Normalization (TD-MPC2): projects latent vector into V-dim simplices.

    Prevents representation collapse and keeps latent dynamics bounded without
    needing harsh gradient clipping.
    """

    def __init__(self, simnorm_dim: int = 8):
        super().__init__()
        self.dim = simnorm_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.view(*shape[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shape)


class NormedLinear(nn.Module):
    """Linear -> LayerNorm -> Mish (or optional SimNorm)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.0,
        act: nn.Module | None = None,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.act = act if act is not None else nn.Mish(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.dropout(x)
        x = self.ln(x)
        return self.act(x)


def mlp(
    in_dim: int,
    mlp_dims: list[int],
    out_dim: int,
    act: nn.Module | None = None,
    dropout: float = 0.0,
) -> nn.Sequential:
    """Build an MLP with NormedLinear hidden layers and optional final activation."""
    layers: list[nn.Module] = []
    dims = [in_dim] + mlp_dims
    for i in range(len(dims) - 1):
        layers.append(NormedLinear(dims[i], dims[i + 1], dropout=dropout if i == 0 else 0.0))
    if act is not None:
        layers.append(NormedLinear(dims[-1], out_dim, act=act))
    else:
        layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm: sign(x) * ln(|x| + 1)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


def two_hot(x: torch.Tensor, num_bins: int = 101, vmin: float = -10.0, vmax: float = 10.0) -> torch.Tensor:
    """Convert scalar targets into two-hot categorical distributions in symlog space."""
    if num_bins == 0:
        return x
    x = symlog(x).clamp(vmin, vmax)
    bin_size = (vmax - vmin) / (num_bins - 1)
    bin_idx = torch.floor((x - vmin) / bin_size).long()
    bin_offset = ((x - vmin) / bin_size - bin_idx.float()).clamp(0.0, 1.0)

    soft_two_hot = torch.zeros(x.shape[0], num_bins, device=x.device, dtype=torch.float32)
    bin_idx = bin_idx.clamp(0, num_bins - 1)
    upper_idx = (bin_idx + 1).clamp(0, num_bins - 1)

    soft_two_hot.scatter_(1, bin_idx.unsqueeze(1), (1.0 - bin_offset).unsqueeze(1))
    soft_two_hot.scatter_add_(1, upper_idx.unsqueeze(1), bin_offset.unsqueeze(1))
    return soft_two_hot


_BINS_CACHE: dict[tuple[torch.device, int, float, float], torch.Tensor] = {}


def _get_bins(device: torch.device, num_bins: int, vmin: float, vmax: float) -> torch.Tensor:
    key = (device, num_bins, vmin, vmax)
    bins = _BINS_CACHE.get(key)
    if bins is None:
        bins = torch.linspace(vmin, vmax, num_bins, device=device, dtype=torch.float32)
        _BINS_CACHE[key] = bins
    return bins


def two_hot_inv(logits: torch.Tensor, num_bins: int = 101, vmin: float = -10.0, vmax: float = 10.0) -> torch.Tensor:
    """Convert categorical logits back into scalar values via symexp(expectation)."""
    if num_bins == 0:
        return logits.squeeze(-1)
    probs = F.softmax(logits.float(), dim=-1)
    bins = _get_bins(logits.device, num_bins, vmin, vmax)
    val = torch.sum(probs * bins, dim=-1)
    return symexp(val)


class BatchedEnsembleMLP(nn.Module):
    """Fused Q-Ensemble MLP: runs all E ensemble members in parallel via torch.bmm."""

    def __init__(self, num_ensemble: int, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.01):
        super().__init__()
        self.num_ensemble = num_ensemble
        self.w1 = nn.Parameter(torch.empty(num_ensemble, in_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_ensemble, 1, hidden_dim))
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.w2 = nn.Parameter(torch.empty(num_ensemble, hidden_dim, hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(num_ensemble, 1, hidden_dim))
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.w3 = nn.Parameter(torch.zeros(num_ensemble, hidden_dim, out_dim))
        self.b3 = nn.Parameter(torch.zeros(num_ensemble, 1, out_dim))

        nn.init.trunc_normal_(self.w1, std=0.02)
        nn.init.trunc_normal_(self.w2, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, in_dim] -> out: [E, B, out_dim]
        h = x.unsqueeze(0).expand(self.num_ensemble, -1, -1)
        h = torch.bmm(h, self.w1) + self.b1
        h = F.mish(self.ln1(self.drop(h)))
        h = torch.bmm(h, self.w2) + self.b2
        h = F.mish(self.ln2(h))
        return torch.bmm(h, self.w3) + self.b3


def soft_ce(
    pred_logits: torch.Tensor,
    target_scalar: torch.Tensor,
    num_bins: int = 101,
    vmin: float = -10.0,
    vmax: float = 10.0,
) -> torch.Tensor:
    """Cross-entropy loss between predicted logits and two-hot encoded scalar targets."""
    log_probs = F.log_softmax(pred_logits.float(), dim=-1)
    target_dist = two_hot(target_scalar.float().reshape(-1), num_bins=num_bins, vmin=vmin, vmax=vmax)
    return -(target_dist * log_probs).sum(dim=-1, keepdim=True)


def squash_gaussian_log_prob(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    eps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reparameterized Tanh-squashed Gaussian sample and exact log-prob."""
    std = log_std.exp()
    pre_tanh = mean + std * eps
    action = torch.tanh(pre_tanh)
    # Gaussian log-prob
    log_prob = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
    # Tanh Jacobian correction: log(1 - tanh^2(x)) = 2 * (log(2) - x - softplus(-2x))
    log_prob = log_prob - 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
    return action, log_prob.sum(dim=-1, keepdim=True)


class RandomShiftAug(nn.Module):
    """DrQ-v2 random spatial shift augmentation for 64x64 RGB images.

    Input: float tensor [B, C, H, W] in [0, 1] or [-0.5, 0.5].
    """

    def __init__(self, pad: int = 4):
        super().__init__()
        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.pad <= 0:
            return x
        n, c, h, w = x.size()
        assert h == w, "RandomShiftAug expects square images"
        padding = (self.pad, self.pad, self.pad, self.pad)
        x = F.pad(x, padding, mode="replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * self.pad, device=x.device, dtype=x.dtype)[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)

        shift = torch.randint(0, 2 * self.pad + 1, size=(n, 1, 1, 2), device=x.device, dtype=x.dtype)
        shift *= 2.0 / (h + 2 * self.pad)
        grid = base_grid + shift
        return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def init_weights(m: nn.Module) -> None:
    """TD-MPC2 style weight initialization."""
    if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, nn.Embedding):
        nn.init.uniform_(m.weight, -0.02, 0.02)
