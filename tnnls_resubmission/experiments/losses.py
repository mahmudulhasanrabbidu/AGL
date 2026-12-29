"""Loss functions for the IEEE TNNLS AGL revision benchmark.

All loss modules take raw model logits (shape ``(B,)`` or ``(B, 1)``) and
binary targets in ``{0, 1}``, casting both internally to ``torch.float32`` so
``bfloat16``/``float16`` backbone autocast never causes epsilon underflow.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PRIMARY_LOSSES = [
    "bce",
    "wbce",
    "focal",
    "gce",
    "asl",
    "agce",
    "jal",
    "agl",
]

ALL_LOSSES = PRIMARY_LOSSES + [
    "bce_eps",
    "sce",
    "label_smoothing",
    "poly1",
    "logit_adj",
]


def _flatten_float32(logits: torch.Tensor, targets: torch.Tensor):
    z = logits.float().view(-1)
    y = targets.float().view(-1)
    return z, y


class BCELossWrapper(nn.Module):
    """Standard numerically-stable Binary Cross-Entropy on logits."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        return F.binary_cross_entropy_with_logits(z, y)


class BCEWithEpsLoss(nn.Module):
    """Symmetric epsilon-stabilized BCE: -(y log(p+eps) + (1-y) log(1-p+eps))."""

    def __init__(self, eps: float = 0.01) -> None:
        super().__init__()
        if eps <= 0.0:
            raise ValueError("eps must be strictly positive")
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        p = torch.sigmoid(z)
        loss = -(
            y * torch.log(p + self.eps)
            + (1.0 - y) * torch.log(1.0 - p + self.eps)
        )
        return loss.mean()


class WeightedBCELoss(nn.Module):
    """Class-weighted BCE scaling positive examples by ``pos_weight``."""

    def __init__(self, pos_weight: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("pos_weight_val", torch.tensor(float(pos_weight), dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        pw = self.pos_weight_val.to(device=z.device, dtype=z.dtype)
        return F.binary_cross_entropy_with_logits(z, y, pos_weight=pw)


class FocalLossBinary(nn.Module):
    """Binary Focal Loss (Lin et al., ICCV 2017) with focusing gamma=2.0."""

    def __init__(self, gamma: float = 2.0, alpha: Optional[float] = None, eps: float = 1e-7) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = alpha
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        p = torch.sigmoid(z)
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        p_t = y * p + (1.0 - y) * (1.0 - p)
        modulating = (1.0 - p_t).clamp(min=0.0).pow(self.gamma)
        loss = modulating * bce
        if self.alpha is not None:
            alpha_t = y * self.alpha + (1.0 - y) * (1.0 - self.alpha)
            loss = alpha_t * loss
        return loss.mean()


class GeneralizedCrossEntropyBinary(nn.Module):
    """Generalized Cross-Entropy (Zhang & Sabuncu, NeurIPS 2018), q in (0, 1]."""

    def __init__(self, q: float = 0.7, eps: float = 1e-7) -> None:
        super().__init__()
        if not (0.0 < q <= 1.0):
            raise ValueError("q must be in (0, 1]")
        self.q = float(q)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        p = torch.sigmoid(z)
        p_t = (y * p + (1.0 - y) * (1.0 - p)).clamp(min=self.eps, max=1.0)
        loss = (1.0 - p_t.pow(self.q)) / self.q
        return loss.mean()


class SymmetricCrossEntropyBinary(nn.Module):
    """Symmetric Cross-Entropy (Wang et al., ICCV 2019) adapted to binary targets.

    RCE for binary one-hot distribution q=(y, 1-y) and prediction (p, 1-p):
      - sum_k p_k log(q_k) = -A * [p*(1-y) + (1-p)*y] = -A * |p - y|,
    where log(0) is clipped to A (e.g. A = -4.0).
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, A: float = -4.0) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.A = float(A)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        p = torch.sigmoid(z)
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        # Exact binary RCE: -(p * (1 - y) * A + (1 - p) * y * A) = (-A) * |p - y|
        rce = (-self.A) * (y * (1.0 - p) + (1.0 - y) * p)
        return (self.alpha * bce + self.beta * rce).mean()


class AsymmetricLossBinary(nn.Module):
    """Asymmetric Loss (Ridnik et al., ICCV 2021) for binary classification."""

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.clip = float(clip)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        p = torch.sigmoid(z)

        # Positive branch (y = 1): use logsigmoid and branch on gamma_pos to avoid
        # 0.0 ** 0.0 -> NaN autograd in PowBackward0 when p == 1.0 in float32.
        log_pos = F.logsigmoid(z)
        if self.gamma_pos > 0.0:
            loss_pos = -((1.0 - p).clamp(min=0.0).pow(self.gamma_pos)) * log_pos
        else:
            loss_pos = -log_pos

        # Negative branch (y = 0) with probability margin shifting
        p_m = (p - self.clip).clamp(min=0.0) if self.clip > 0.0 else p
        log_neg = torch.log((1.0 - p_m).clamp(min=self.eps))
        if self.gamma_neg > 0.0:
            loss_neg = -(p_m.pow(self.gamma_neg)) * log_neg
        else:
            loss_neg = -log_neg

        return (y * loss_pos + (1.0 - y) * loss_neg).mean()


class AGLLoss(nn.Module):
    """Domain-safe C^1 tangent-extended Asymmetric Generalized Logarithmic (AGL) Loss.

    Core unified form on the safe domain p in [eps + delta, 1]:
      L_AGL(y, p; eps) = -log((1 - y - p + eps) * (-1)^y)
        = -log(p - eps)      if y = 1,
        = -log(1 - p + eps)  if y = 0.

    For y = 1 and p < p0 = eps + delta, a C^1 linear tangent extension:
      L_AGL(1, p) = -log(delta) - (p - p0) / delta
    eliminates the log singularity / NaN at p <= eps while preserving convexity,
    C^1 differentiability, and an exact finite gradient bound 1 / delta.
    """

    def __init__(self, eps: float = 0.01, delta: Optional[float] = None) -> None:
        super().__init__()
        if not (0.0 < eps < 0.5):
            raise ValueError(f"eps must be in (0, 0.5), got {eps}")
        self.eps = float(eps)
        self.delta = float(delta) if delta is not None else max(0.1 * self.eps, 1e-6)
        self.p0 = self.eps + self.delta
        if self.p0 >= 1.0:
            raise ValueError(f"eps + delta must be < 1.0, got {self.p0}")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        p = torch.sigmoid(z)

        # Positive branch (y = 1): safe clamping prevents 0 * inf = NaN inside torch.where
        safe_pos_arg = torch.clamp(p - self.eps, min=self.delta)
        log_branch_pos = -torch.log(safe_pos_arg)
        lin_branch_pos = -math.log(self.delta) - (p - self.p0) / self.delta
        loss_pos = torch.where(p >= self.p0, log_branch_pos, lin_branch_pos)

        # Negative branch (y = 0): argument 1 - p + eps >= eps > 0 always
        loss_neg = -torch.log(1.0 - p + self.eps)

        return (y * loss_pos + (1.0 - y) * loss_neg).mean()


class AsymmetricGCEBinary(nn.Module):
    """Asymmetric Generalized Cross-Entropy (Zhou et al., IEEE TPAMI 2023)."""

    def __init__(self, a: float = 1.0, q: float = 1.5) -> None:
        super().__init__()
        self.a = float(a)
        self.q = float(q)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        p = torch.sigmoid(z)
        p_t = y * p + (1.0 - y) * (1.0 - p)
        loss = ((self.a + 1.0) ** self.q - (self.a + p_t).pow(self.q)) / self.q
        return loss.mean()


class JointAsymmetricLossBinary(nn.Module):
    """Joint Asymmetric Loss (JAL; Wang, Liu, Zhou et al., ICCV 2025) for K=2.

    Combines active Normalized Cross-Entropy (NCE) with passive Asymmetric MSE
    (AMSE): L_JAL = alpha * NCE + beta * AMSE, avoiding symmetric underfitting.
    """

    def __init__(self, alpha: float = 1.0, beta: float = 1.0, a: float = 2.0, eps: float = 1e-7) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.a = float(a)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        p = torch.sigmoid(z).clamp(min=self.eps, max=1.0 - self.eps)
        p_t = y * p + (1.0 - y) * (1.0 - p)
        denom = -torch.log(p) - torch.log(1.0 - p)
        nce = -torch.log(p_t) / denom.clamp(min=1e-6)
        amse = 0.5 * ((self.a - p_t).pow(2) + (1.0 - p_t).pow(2))
        return (self.alpha * nce + self.beta * amse).mean()


class LabelSmoothingBCELoss(nn.Module):
    """Binary Cross-Entropy with label smoothing (Szegedy et al., CVPR 2016)."""

    def __init__(self, smoothing: float = 0.1) -> None:
        super().__init__()
        self.smoothing = float(smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        y_smooth = y * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(z, y_smooth)


class Poly1BCELoss(nn.Module):
    """Poly-1 Binary Cross-Entropy (Leng et al., ICLR 2022)."""

    def __init__(self, epsilon: float = 1.0) -> None:
        super().__init__()
        self.epsilon = float(epsilon)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        p = torch.sigmoid(z)
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        p_t = y * p + (1.0 - y) * (1.0 - p)
        return (bce + self.epsilon * (1.0 - p_t)).mean()


class LogitAdjustmentBCELoss(nn.Module):
    """Binary Logit Adjustment Loss (Menon et al., ICLR 2021).

    Adds prior log-odds offset ``tau * log(pi / (1 - pi))`` to raw logits during
    training so the Bayes-optimal raw score satisfies ``sigma(z*) >= 0.5 <=> eta >= pi``
    at ``tau = 1.0`` and admits the exact closed-form calibration inverse
    ``eta_cal = sigma(z + tau * log(pi / (1 - pi)))``.
    """

    def __init__(self, pos_rate: float = 0.5, tau: float = 1.0) -> None:
        super().__init__()
        pi = min(max(float(pos_rate), 1e-6), 1.0 - 1e-6)
        self.pos_rate = pi
        self.tau = float(tau)
        offset = self.tau * math.log(pi / (1.0 - pi))
        self.register_buffer("logit_offset", torch.tensor(offset, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z, y = _flatten_float32(logits, targets)
        off = self.logit_offset.to(device=z.device, dtype=z.dtype)
        return F.binary_cross_entropy_with_logits(z + off, y)


def build_loss(
    name: str,
    pos_weight: float = 1.0,
    eps: float = 0.01,
    delta: Optional[float] = None,
    pos_rate: float = 0.5,
    **kwargs,
) -> nn.Module:
    """Instantiate a binary classification loss module by canonical name."""
    key = name.lower().strip()
    factories: Dict[str, Callable[[], nn.Module]] = {
        "bce": lambda: BCELossWrapper(),
        "bce_eps": lambda: BCEWithEpsLoss(eps=eps),
        "wbce": lambda: WeightedBCELoss(pos_weight=pos_weight),
        "focal": lambda: FocalLossBinary(gamma=float(kwargs.get("gamma", 2.0))),
        "gce": lambda: GeneralizedCrossEntropyBinary(q=float(kwargs.get("q", 0.7))),
        "sce": lambda: SymmetricCrossEntropyBinary(
            alpha=float(kwargs.get("alpha", 0.5)),
            beta=float(kwargs.get("beta", 0.5)),
            A=float(kwargs.get("A", -4.0)),
        ),
        "asl": lambda: AsymmetricLossBinary(
            gamma_pos=float(kwargs.get("gamma_pos", 0.0)),
            gamma_neg=float(kwargs.get("gamma_neg", 4.0)),
            clip=float(kwargs.get("clip", 0.05)),
        ),
        "agl": lambda: AGLLoss(eps=eps, delta=delta),
        "agl_05": lambda: AGLLoss(eps=0.05, delta=delta),
        "agce": lambda: AsymmetricGCEBinary(
            a=float(kwargs.get("a", 1.0)),
            q=float(kwargs.get("q", 1.5)),
        ),
        "jal": lambda: JointAsymmetricLossBinary(
            alpha=float(kwargs.get("alpha", 1.0)),
            beta=float(kwargs.get("beta", 1.0)),
            a=float(kwargs.get("a", 2.0)),
        ),
        "label_smoothing": lambda: LabelSmoothingBCELoss(
            smoothing=float(kwargs.get("smoothing", 0.1))
        ),
        "poly1": lambda: Poly1BCELoss(epsilon=float(kwargs.get("epsilon", 1.0))),
        "logit_adj": lambda: LogitAdjustmentBCELoss(
            pos_rate=pos_rate,
            tau=float(kwargs.get("tau", 1.0)),
        ),
    }
    if key not in factories:
        raise ValueError(f"Unknown loss '{name}'. Available: {list(factories.keys())}")
    return factories[key]()
