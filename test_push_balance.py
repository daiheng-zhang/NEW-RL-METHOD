"""Checks of the arithmetic in push_balance.py. Run: python test_push_balance.py"""

import math

from push_balance import NO, YES, KappaController, dr_grpo_advantages, group_weights


def _groups(correct_counts, n_samples=8):
    """One group per entry: `k` of `n_samples` samples are correct (reward 1)."""
    return [dr_grpo_advantages([1.0] * k + [0.0] * (n_samples - k)) for k in correct_counts]


def _push_toward_label(adv):
    # Advantages in a group sum to zero, so the positive part is half of sum|A|.
    return sum(a for a in adv if a > 0)


def test_kappa_one_cancels_the_two_sides():
    yes = _groups([6, 7, 5, 8, 4, 6])
    no = _groups([2, 3, 1, 4, 5, 2])
    adv = yes + no
    labels = [YES] * len(yes) + [NO] * len(no)
    w = group_weights(adv, labels, kappa=1.0, evidence_floor=1e-9)
    toward_yes = sum(w.weights[i] * _push_toward_label(adv[i]) for i in range(len(yes)))
    toward_no = sum(w.weights[i] * _push_toward_label(adv[i]) for i in range(len(yes), len(adv)))
    assert math.isclose(toward_yes, toward_no, rel_tol=1e-12)


def test_kappa_scales_the_yes_side_only():
    adv = _groups([6, 5]) + _groups([2, 3])
    labels = [YES, YES, NO, NO]
    w1 = group_weights(adv, labels, kappa=1.0)
    w2 = group_weights(adv, labels, kappa=2.0)
    assert math.isclose(w2.weights[0], 2 * w1.weights[0])
    assert w2.weights[2] == w1.weights[2]


def test_no_signal_on_the_no_side_means_no_update():
    adv = _groups([6, 5, 7]) + _groups([8, 8, 8])  # every No question fully correct
    w = group_weights(adv, [YES] * 3 + [NO] * 3, kappa=2.0)
    assert w.push_no == 0.0
    assert w.weights == [0.0] * 6
    assert not w.updates


def test_evidence_scale():
    # One No group with 4 of 8 correct has sum|A| = 4.
    adv = _groups([6]) + _groups([4])
    w = group_weights(adv, [YES, NO], kappa=1.0, evidence_floor=15.0)
    assert math.isclose(w.push_no, 4.0)
    assert math.isclose(w.scale, 4.0 / 15.0)
    assert math.isclose(w.weights[1], 4.0 / 15.0)
    # Four such groups give P_N = 16 >= 15, so the scale saturates at 1.
    adv = _groups([6]) + _groups([4, 4, 4, 4])
    w = group_weights(adv, [YES] + [NO] * 4, kappa=1.0, evidence_floor=15.0)
    assert w.scale == 1.0


def test_no_yes_signal_is_handled():
    adv = _groups([8, 8]) + _groups([4, 4, 4, 4])
    w = group_weights(adv, [YES, YES] + [NO] * 4, kappa=1.0)
    assert w.push_yes == 0.0
    assert w.weights[:2] == [0.0, 0.0]
    assert w.weights[2] == 1.0


def test_controller_direction_and_clipping():
    c = KappaController()
    assert c.step(0.3) > 1.0          # too few Yes answers -> strengthen the Yes side
    c = KappaController()
    assert c.step(0.7) < 1.0          # too many Yes answers -> weaken the Yes side
    c = KappaController()
    assert math.isclose(c.step(0.5), 1.0)
    c = KappaController()
    assert c.step(0.0) == 2.0         # exp(1.515) is clipped to 2
    c = KappaController()
    assert c.step(1.0) == 0.5


def test_controller_integral_accumulates():
    c = KappaController()
    for _ in range(10):
        c.step(0.4)
    assert math.isclose(c.integral, 10 * 0.03 * 0.1)
    # With the error back at zero the integral alone keeps kappa above 1.
    assert math.isclose(c.step(0.5), math.exp(0.03))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} checks passed")
