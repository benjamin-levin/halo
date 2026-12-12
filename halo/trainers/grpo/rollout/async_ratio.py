"""rollout_draft_async_ratio: auto. A closed-loop async ratio for rollout_draft_prefetch: the share of rounds requested
early follows a staleness budget instead of a fixed fraction. The control law is on :class:`AsyncRatioController`."""

from __future__ import annotations

import fractions
import math
from collections.abc import Sequence
from dataclasses import dataclass

AUTO = "auto"

# Weight of each new gap measurement in its EMA: about a ten-step memory, steadier than the per-step gap, which moves
# with each round's prompts.
GAP_EMA = 0.1
# The upward step without a drift measurement, as a share of eta (0.025 at eta 0.25): a tenth of the largest move on a
# measurement. Between two early rounds at ratio r come about (1-r)/r on-policy ones, so the ratio settles where
# eta*|e| = eta*RELAX*(1-r)/r: drift twice the budget holds it near r_min, drift 20% over it near 1/3, and a run held
# low still climbs back (r_min to 1 in ~36 on-policy rounds) once the drift falls under the budget.
RELAX = 0.1
# The accumulator's resolution, as the fixed ratio's schedule (``prefetches_after``) uses.
_DENOMINATOR = 1 << 20


def is_auto(ratio) -> bool:
    return isinstance(ratio, str) and ratio == AUTO


@dataclass(frozen=True)
class AsyncRatioSettings:
    budget: float = 2.0
    init: float = 0.5
    minimum: float = 0.1
    eta: float = 0.25


class AsyncRatioController:
    """Deterministic: the same measurements in the same order give the same decisions, on any rank.

    The signal is ``prefetch/drift_mean`` measured on early (one-step-stale) rounds: mean |log pi_now - log pi_sampling|
    over loss tokens. Reward is not used: per-step reward on a small group is far too noisy to steer by. The budget is
    ``budget x g``, with ``g`` an EMA of the trainer-vs-engine log-prob gap (``sampling/sampling_logp_difference/mean``),
    so it scales with the model and its numerics instead of being a fixed number of nats.

    At each round boundary, on the measurements every rank sent since the last one (summed in rank order, so every rank
    reads the same numbers and takes the same branch)::

        g <- d_gap                          (first gap measured)
        g <- g + GAP_EMA * (d_gap - g)      (later)
        e  = clip((budget*g - d) / (budget*g), -1, 1)    (an early round's drift d was measured)
        r <- clip(r + eta * e, r_min, 1)
        r <- min(1, r + eta * RELAX)        (no drift measured: an on-policy round, so probe back up slowly)
        (drift measured but no gap yet: r held)
        acc += r;  early iff acc >= 1, then acc -= 1

    The accumulator is Bresenham's with a varying step: any constant ``r`` gives the evenly spread schedule of the fixed
    ratio, and a moving one keeps the early rounds evenly spaced as it moves. ``r_min`` > 0 keeps some rounds early, so
    the drift stays observable.
    """

    def __init__(self, settings: AsyncRatioSettings | None = None):
        self.settings = settings = settings or AsyncRatioSettings()
        self.ratio = float(settings.init)
        self.gap: float | None = None
        self._acc = fractions.Fraction(0)
        # Measured since the last boundary on this rank: (drift sum, drift count, gap sum, gap count).
        self._pending = [0.0, 0, 0.0, 0]

    @property
    def budget_nats(self) -> float | None:
        return None if self.gap is None else self.settings.budget * self.gap

    def record_drift(self, drift: float) -> None:
        """One micro-batch's mean drift on an early round."""
        if math.isfinite(drift):
            self._pending[0] += drift
            self._pending[1] += 1

    def record_gap(self, gap: float) -> None:
        if math.isfinite(gap):
            self._pending[2] += gap
            self._pending[3] += 1

    def take_pending(self) -> list:
        """This rank's measurements since the last boundary, cleared."""
        pending, self._pending = self._pending, [0.0, 0, 0.0, 0]
        return pending

    def step(self, per_rank: Sequence[Sequence]) -> bool:
        """Every rank's ``take_pending``, in rank order: update the ratio, then whether the next round is early."""
        drift_sum = sum(float(p[0]) for p in per_rank)
        drift_n = sum(int(p[1]) for p in per_rank)
        gap_sum = sum(float(p[2]) for p in per_rank)
        gap_n = sum(int(p[3]) for p in per_rank)
        self.update(drift_sum / drift_n if drift_n else None, gap_sum / gap_n if gap_n else None)
        return self.advance()

    def update(self, drift: float | None, gap: float | None) -> None:
        s = self.settings
        if gap is not None:
            self.gap = gap if self.gap is None else self.gap + GAP_EMA * (gap - self.gap)
        if drift is None:
            self.ratio = min(1.0, self.ratio + s.eta * RELAX)
            return
        if self.gap is None:  # no budget yet: hold
            return
        target = s.budget * self.gap
        error = (target - drift) / target if target > 0 else (1.0 if drift <= 0 else -1.0)
        error = max(-1.0, min(1.0, error))
        self.ratio = max(s.minimum, min(1.0, self.ratio + s.eta * error))

    def advance(self) -> bool:
        """Bresenham: add the ratio, and spend one early round each time the sum reaches one."""
        self._acc += fractions.Fraction(self.ratio).limit_denominator(_DENOMINATOR)
        if self._acc >= 1:
            self._acc -= 1
            return True
        return False
