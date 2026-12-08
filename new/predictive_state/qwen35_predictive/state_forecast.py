"""Multi-horizon GDN state-sketch prediction and causal feedback into Native MTP.

A committed-prefix GDN cache is read exactly once by the drafter. After each
speculative token the predictor forecasts its possible future state sketch;
only the *next* proposal may see that forecast. Ground-truth future states
are used strictly after sampling to compute an offline supervised loss.
The target cache is never overwritten by a forecast.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .features import FixedStateSketch


class StateForecastFeedback(nn.Module):
    def __init__(self, *, hidden: int = 2560, sketch_rank: int = 8,
                 width: int = 256, active_delta: bool = True):
        super().__init__()
        self.hidden = hidden
        self.active_delta = bool(active_delta)
        self.sketch = FixedStateSketch(rank=sketch_rank)
        d = self.sketch.output_dim
        self.predictor = nn.Sequential(
            nn.LayerNorm(hidden + d + 1),
            nn.Linear(hidden + d + 1, width),
            nn.GELU(),
            nn.Linear(width, d),
        )
        self.feedback = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, hidden, bias=False),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)
        nn.init.zeros_(self.feedback[-1].weight)

    def forward(self, native_hidden: torch.Tensor, start_state: torch.Tensor,
                *, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Called after consuming the j-th proposed token, before q_(j+1).

        It is forbidden to pass teacher-future states or logits to this method.
        """
        if not isinstance(step, int) or step < 1:
            raise ValueError("forecast step must be positive")
        if native_hidden.ndim != 2 or native_hidden.shape[-1] != self.hidden:
            raise ValueError("MTP hidden shape mismatch")
        anchor = self.sketch(start_state).to(native_hidden.device)
        if anchor.shape[0] != native_hidden.shape[0]:
            raise ValueError("state batch does not match MTP hidden")
        step_code = torch.full(
            (native_hidden.shape[0], 1), step / 8.0,
            device=native_hidden.device, dtype=torch.float32)
        prediction = self.predictor(torch.cat((
            native_hidden.float(), anchor, step_code), dim=-1))
        delta_for_feedback = prediction if self.active_delta else torch.zeros_like(prediction)
        correction = self.feedback(torch.cat((anchor, delta_for_feedback), dim=-1))
        return prediction, correction

    def loss(self, predictions: torch.Tensor, start_state: torch.Tensor,
             future_states: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """Labels for EVERY proposed token must match exactly its draft prefix.

        future_states[:,j] is the frozen teacher state after draft[:j+1].
        No label is available during sample() or replay().
        """
        if future_states.ndim != 5 or tuple(future_states.shape[2:]) != (32, 128, 128):
            raise ValueError("expected true teacher trajectory [B,K,32,128,128]")
        b, k = future_states.shape[:2]
        d = self.sketch.output_dim
        if predictions.shape != (b, k, d):
            raise ValueError("predictions and true states must align at each horizon")
        with torch.no_grad():
            start = self.sketch(start_state).unsqueeze(1)
            future = self.sketch(
                future_states.detach().reshape(b * k, 32, 128, 128)
            ).reshape(b, k, d)
            delta = future - start
            denominator = delta.square().mean().clamp_min(1e-4)
            zero_nmse = delta.square().mean() / denominator
        value = F.mse_loss(predictions.float(), delta) / denominator
        if not bool(torch.isfinite(value.detach())):
            raise FloatingPointError("nonfinite GDN forecast state loss")
        return value, {
            "state_prediction_nmse": float(value.detach()),
            "state_zero_delta_nmse": float(zero_nmse),
            "state_delta_rms": float(delta.square().mean().sqrt()),
        }
