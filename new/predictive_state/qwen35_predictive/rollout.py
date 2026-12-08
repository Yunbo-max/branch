"""Causal K-token native MTP rollout; replay on the exact sampled token IDs.

Qwen's released MTP head is reused recursively with its own cache. Only
the small readout adapter is trained. No full backbone call between proposals;
future target logits/state are computed only AFTER a complete block is drafted.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .features import select_source
from .heads import NativeReadoutAdapter, StateJumpHead
from .state_forecast import StateForecastFeedback

CASES = ("c00_native", "c01_gdn", "c02_gqa", "c03_fusion", "c04_state",
         "c05_forecast", "c05_anchor")


@dataclass
class Draft:
    ids: torch.Tensor  # [1,K]
    q_probs: torch.Tensor  # [1,K,V], detached and exact distribution used for sampling
    logits: torch.Tensor  # [1,K,V], can require adapter gradients on replay
    last_hidden: torch.Tensor  # [1,D], adapter-conditioned after consuming K-th token
    state_forecasts: torch.Tensor | None = None  # causal predicted deltas after each proposal


class PredictiveMTP(nn.Module):
    def __init__(self, *, case: str, hidden: int = 2560,
                 rank: int = 128, state_weight: float = 0.1):
        super().__init__()
        if case not in CASES:
            raise ValueError("invalid case")
        if state_weight < 0:
            raise ValueError("state_weight cannot be negative")
        self.case = case
        self.hidden = hidden
        self.state_weight = state_weight
        self.adapter = NativeReadoutAdapter(hidden=hidden, rank=rank) if case != "c00_native" else None
        self.state_head = StateJumpHead(hidden=hidden) if case == "c04_state" else None
        self.forecaster = (StateForecastFeedback(hidden=hidden, active_delta=case == "c05_forecast")
                           if case in {"c05_forecast", "c05_anchor"} else None)

    def feature(self, gdn: torch.Tensor, gqa: torch.Tensor) -> torch.Tensor:
        return select_source(self.case, gdn, gqa).detach()

    @staticmethod
    def _next_native_mtp(backend, native_hidden: torch.Tensor, token: torch.Tensor,
                         past, position: int):
        """One native MTP step with the REQUIRED full-prefix prefill at j=0.

        Official AKR's pretrained MTP receives ALL backbone prefix hidden rows
        and a shifted token embedding sequence on its very first call.
        Treating this as one isolated MTP token loses context and is not the
        released MTP baseline. After prefill, its own causal cache is reused
        for each additional speculative token (no new target Backbone call).
        """
        with torch.no_grad():
            prefix_hidden = getattr(backend, "_mtp_prefill_hidden", None)
            prefix_tokens = getattr(backend, "_mtp_prefill_tokens", None)
            if prefix_hidden is None or prefix_tokens is None:
                raise RuntimeError("call backend.boundary on this accepted prefix before drafting")
            p = prefix_tokens.shape[1]
            if prefix_hidden.shape != (1, p, backend.hidden) or token.shape != (1,):
                raise RuntimeError("stale or misaligned native MTP prefix context")
            if position == 0:
                if past is not None:
                    raise RuntimeError("first MTP prefill may not use a draft cache")
                # Row t combines h_t with embedding of x_(t+1), including
                # the sampled first draft token for the last prefix row.
                shifted = torch.cat((prefix_tokens[:, 1:], token[:, None]), dim=1)
                next_embeddings = backend.base.model.embed_tokens(shifted)
                out, new_past = backend.mtp(
                    prefix_hidden, next_embeddings,
                    past_key_values=None, use_cache=True, start_position=0,
                )
                if out.shape != (1, p, backend.hidden):
                    raise RuntimeError("MTP full-prefix prefill output shape mismatch")
            else:
                if past is None:
                    raise RuntimeError("native MTP draft cache missing after prefill")
                next_embeddings = backend.base.model.embed_tokens(token[:, None])
                out, new_past = backend.mtp(
                    native_hidden[:, None, :], next_embeddings,
                    past_key_values=past, use_cache=True,
                    start_position=p + position - 1,
                )
                if out.shape != (1, 1, backend.hidden):
                    raise RuntimeError("native MTP cached step shape mismatch")
        return out[:, -1, :].detach(), new_past

    def project(self, backend, native_hidden: torch.Tensor, feature: torch.Tensor,
                *, forecast_correction: torch.Tensor | None = None):
        effective = native_hidden if self.adapter is None else self.adapter(native_hidden, feature)
        if forecast_correction is not None:
            if forecast_correction.shape != effective.shape:
                raise ValueError("forecast feedback must match native hidden")
            effective = effective.float() + forecast_correction
        logits = backend.base.lm_head(effective.to(backend.base.lm_head.weight.dtype))
        return logits.float(), effective

    def _steps(self, backend, boundary: torch.Tensor, feature: torch.Tensor,
               length: int, *, ids: torch.Tensor | None, generator,
               start_state: torch.Tensor | None = None):
        if length < 1:
            raise ValueError("length must be positive")
        if boundary.shape != (1, backend.hidden) or feature.shape != boundary.shape:
            raise ValueError("boundary source is not aligned with the native model")
        if ids is not None and (ids.shape != (1, length) or ids.dtype != torch.long):
            raise ValueError("replay requires [1,K] int64 tokens")
        if self.forecaster is not None and start_state is None:
            raise ValueError("C05 requires real accepted-prefix GDN state")
        native = boundary.detach()
        cache = None
        sampled, probs, predictions, forecasts = [], [], [], []
        forecast_correction = None
        first_effective = boundary
        for j in range(length):
            if j == 0:
                # First token ALWAYS comes from the original frozen target main head.
                # This also makes C00 native identical to all C01..C04 for token 1.
                current = backend.base.lm_head(boundary).float()
            else:
                current, first_effective = self.project(
                    backend, native, feature, forecast_correction=forecast_correction)
            predictions.append(current)
            q = F.softmax(current.detach().float(), dim=-1)
            probs.append(q)
            if ids is None:
                tok = torch.multinomial(q, num_samples=1, generator=generator).reshape(1)
            else:
                tok = ids[:, j]
            sampled.append(tok)
            native, cache = self._next_native_mtp(backend, native, tok, cache, j)
            if self.forecaster is not None:
                delta, forecast_correction = self.forecaster(
                    native, start_state, step=j + 1)
                forecasts.append(delta)
        # Native hidden after consuming the complete K-token draft. This is
        # causally available before the target verifies the block.
        last_effective = native if self.adapter is None else self.adapter(native, feature)
        return Draft(ids=torch.stack(sampled, 1),
                     q_probs=torch.stack(probs, 1).detach(),
                     logits=torch.stack(predictions, 1),
                     last_hidden=last_effective,
                     state_forecasts=torch.stack(forecasts, 1) if forecasts else None)

    @torch.no_grad()
    def sample(self, backend, boundary: torch.Tensor, gdn: torch.Tensor,
               gqa: torch.Tensor, *, horizon: int, generator=None,
               start_state: torch.Tensor | None = None):
        return self._steps(backend, boundary, self.feature(gdn, gqa), horizon,
                           ids=None, generator=generator, start_state=start_state)

    def replay(self, backend, boundary: torch.Tensor, gdn: torch.Tensor,
               gqa: torch.Tensor, draft_ids: torch.Tensor,
               *, start_state: torch.Tensor | None = None):
        return self._steps(backend, boundary, self.feature(gdn, gqa),
                           draft_ids.shape[1], ids=draft_ids, generator=None,
                           start_state=start_state)

    def state_loss(self, draft: Draft, start_state: torch.Tensor, future_state: torch.Tensor):
        if self.state_head is not None:
            return self.state_head.loss(draft.last_hidden, start_state, future_state)
        if self.forecaster is not None and draft.state_forecasts is not None:
            return self.forecaster.loss(draft.state_forecasts, start_state, future_state)
        raise RuntimeError("state loss requires C04 final state or C05 true state trajectory")

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)
