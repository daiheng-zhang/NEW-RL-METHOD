"""Push-balanced weighting for Dr. GRPO under skewed binary labels.

Reference implementation written from the description of the method in
README.md. It is NOT the agent's original training code and has not been run
inside a training loop; see "Open details" in the README for the choices that
the description leaves open.

Usage inside one training step::

    controller = KappaController()                 # create once, keep across steps
    ...
    kappa = controller.step(calib_yes_rate)        # measurement only, no gradient
    w = group_weights(advantages, labels, kappa)   # one weight per question group
    loss = -sum(w.weights[g] * A[g][i] * logprob[g][i] ...)  # usual Dr. GRPO sum
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

YES = "yes"
NO = "no"


@dataclass
class KappaController:
    """PI controller that turns the Yes rate on held-out calibration questions
    into the balance factor kappa.

    e = s - target;  I <- I - ki * e;  log kappa = I - kp * e;
    kappa is clipped to [kappa_min, kappa_max].
    """

    target: float = 0.5
    kp: float = 3.0
    ki: float = 0.03
    kappa_min: float = 0.5
    kappa_max: float = 2.0
    integral: float = 0.0

    def step(self, yes_rate: float) -> float:
        error = yes_rate - self.target
        # Open choice: the integral is updated before kappa is computed.
        self.integral -= self.ki * error
        kappa = math.exp(self.integral - self.kp * error)
        return min(self.kappa_max, max(self.kappa_min, kappa))


@dataclass
class GroupWeights:
    weights: list[float]  # one weight per question group, same order as the input
    push_yes: float       # P_Y: sum of |advantage| over Yes-labelled groups
    push_no: float        # P_N: sum of |advantage| over No-labelled groups
    scale: float          # evidence scale min(1, P_N / evidence_floor)
    updates: bool         # False when the step carries no gradient at all


def group_weights(
    advantages: Sequence[Sequence[float]],
    labels: Sequence[str],
    kappa: float,
    evidence_floor: float = 15.0,
) -> GroupWeights:
    """Per-group loss weights for one step.

    advantages: for each question group, the Dr. GRPO advantages of its samples
        (reward minus the group mean, no std normalisation).
    labels: gold label of each group, "yes" or "no".
    kappa: balance factor from KappaController.step.
    evidence_floor: P_N below this value scales the whole step down linearly.
    """
    if len(advantages) != len(labels):
        raise ValueError("advantages and labels must have the same length")
    for label in labels:
        if label not in (YES, NO):
            raise ValueError(f"label must be 'yes' or 'no', got {label!r}")

    push = {YES: 0.0, NO: 0.0}
    for adv, label in zip(advantages, labels):
        push[label] += sum(abs(a) for a in adv)
    push_yes, push_no = push[YES], push[NO]

    scale = min(1.0, push_no / evidence_floor)
    weight_no = scale
    # Open choice: with P_Y = 0 the Yes groups carry no gradient anyway.
    weight_yes = scale * kappa * push_no / push_yes if push_yes > 0 else 0.0

    weights = [weight_yes if label == YES else weight_no for label in labels]
    return GroupWeights(
        weights=weights,
        push_yes=push_yes,
        push_no=push_no,
        scale=scale,
        updates=push_no > 0,
    )


def dr_grpo_advantages(rewards: Sequence[float]) -> list[float]:
    """Dr. GRPO advantage of each sample in one group: reward minus group mean."""
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]
