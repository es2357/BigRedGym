"""Compare live gait classification with the sweep on identical contact traces."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gym.utils.gait_classifier import GaitClassifier, classify_relative_phases
from scripts import measure_gains_responses as sweep


IDEAL_PHASES = {
    "Trot": (0.5, 0.5, 0.0),
    "Pace": (0.5, 0.0, 0.5),
    "Bound": (0.0, 0.5, 0.5),
    "Pronk": (0.0, 0.0, 0.0),
}


class TraceEnv:
    """Feed recorded normalized GRFs through the actual sweep playback code."""

    LEG_NAMES = ("FL", "FR", "RL", "RR")

    def __init__(self, trace, upright=None, dt=0.02):
        self.trace = torch.tensor(trace, dtype=torch.float32)
        self.upright = np.ones(len(trace)) if upright is None else upright
        self.num_envs = 1
        self.device = "cpu"
        self.cfg = SimpleNamespace()
        self.dt = dt
        self.max_episode_length = len(trace)
        self.max_episode_length_s = len(trace) * dt
        self.root_states = torch.zeros(1, 13)
        self.commands = torch.zeros(1, 3)
        self.gravity_vec = torch.tensor([[0.0, 0.0, -1.0]])
        self.projected_gravity = self.gravity_vec.clone()
        self.grf = torch.zeros(1, 4)
        self.exit = False
        self.index = 0

    def step(self):
        # The trace uses FR, FL, RR, RL; Go2 stores FL, FR, RL, RR.
        self.grf[0] = self.trace[self.index, [1, 0, 3, 2]]
        self.projected_gravity[0, 2] = -float(self.upright[self.index])
        self.index += 1

    def _reward_tracking_lin_vel(self):
        return torch.zeros(1)


class TraceRunner:
    actor_cfg = {"actions": [], "disable_actions": False}

    def get_inference_actions(self):
        return None

    def set_actions(self, *_args):
        pass


def contact_trace(phases, cycles=10):
    """One 0.4 s cycle, with a short 0.08 s contact pulse on each foot."""
    if isinstance(phases, tuple):
        phases = [phases] * cycles
    trace = np.zeros((20 * len(phases) + 20, 4))
    for cycle, offsets in enumerate(phases):
        reference = 10 + 20 * cycle
        for leg, offset in enumerate((0.0, *offsets)):
            start = reference + round(20 * offset)
            trace[start : start + 4, leg] = 0.8
    return trace


def feed_classifier(trace, upright=None, dt=0.02):
    classifier = GaitClassifier()
    values = np.ones(len(trace)) if upright is None else upright
    results = [
        classifier.update(i * dt, grf, upright=float(values[i]))
        for i, grf in enumerate(trace)
    ]
    return classifier, results


def sweep_summary(trace, upright=None):
    env = TraceEnv(trace, upright)
    sweep.add_gait_tracking(env)
    _, _, _, phases, count, concentration, duration = sweep.play(env, TraceRunner())
    distances = torch.stack(
        [
            sweep.gait_distance(phases, torch.tensor([offsets]))[0]
            for offsets in sweep.GAIT_OFFSETS.values()
        ]
    )
    distance, index = distances.min(dim=0)
    label = sweep.GAIT_ORDER[int(index)]
    if distance > sweep.GAIT_SIMILARITY_THRESHOLD:
        label = "Transition"
    if concentration[0] < sweep.GAIT_CONCENTRATION_THRESHOLD:
        label = "Transition"
    if count[0] < sweep.MIN_GAIT_CYCLES:
        label = "Failed"
    return label, phases[0], count[0], concentration[0], duration[0], distances


def assert_summary_matches_sweep(trace, upright=None):
    _, results = feed_classifier(trace, upright)
    result = results[-1]
    label, phases, count, concentration, duration, distances = sweep_summary(
        trace, upright
    )
    assert result.label == label
    assert result.num_cycles == int(count)
    assert result.cycles_used == min(int(count), 5)
    assert result.valid == (label != "Failed")
    if count >= 5:
        # Zero and one are the same point on the phase circle.
        errors = (np.asarray(result.relative_phases) - phases.numpy() + 0.5) % 1 - 0.5
        np.testing.assert_allclose(errors, 0.0, atol=2e-6)
        assert result.concentration == pytest.approx(float(concentration), abs=2e-6)
        assert result.cycle_period_s == pytest.approx(float(duration), abs=2e-6)
        assert result.distance == pytest.approx(float(distances.min()), abs=2e-6)
    return result, results


@pytest.mark.parametrize("gait", IDEAL_PHASES)
def test_ideal_contacts_match_sweep_results(gait):
    result, _ = assert_summary_matches_sweep(contact_trace(IDEAL_PHASES[gait]))

    assert result.label == gait
    assert result.distance == pytest.approx(0.0, abs=2e-6)
    assert result.concentration == pytest.approx(1.0)
    assert result.cycles_used == 5


@pytest.mark.parametrize("case", ["jitter", "missing_leg", "not_upright", "stopped"])
def test_tracking_buffers_match_sweep_at_every_sample(case):
    phases = [IDEAL_PHASES["Trot"]] * 10
    if case == "jitter":
        phases = [
            (0.5 + (-0.05 if i % 2 else 0.05), 0.5, -0.05 if i % 2 else 0.05)
            for i in range(10)
        ]
    trace = contact_trace(phases)
    upright = np.ones(len(trace))
    if case == "missing_leg":
        trace[:, 2] = 0.0
    elif case == "not_upright":
        upright[45:100] = -1.0
    elif case == "stopped":
        trace[165:] = 0.0
    reference = TraceEnv(trace, upright)
    sweep.add_gait_tracking(reference)
    classifier = GaitClassifier()

    for i, grf in enumerate(trace):
        reference.step()
        sweep.update_foot_contacts(reference, i * reference.dt)
        result = classifier.update(i * reference.dt, grf, upright=float(upright[i]))
        assert result.num_cycles == len(reference.gait_cycles[0])
        torch.testing.assert_close(
            classifier.new_foot_contacting,
            reference.new_foot_contacting[0, [1, 0, 3, 2]],
        )
        torch.testing.assert_close(
            classifier.foot_contact_times,
            reference.foot_contact_times[0, [1, 0, 3, 2]],
        )
        if reference.gait_cycles[0]:
            np.testing.assert_allclose(
                classifier.gait_cycles, reference.gait_cycles[0], atol=2e-6
            )
    assert_summary_matches_sweep(trace, upright)


def test_strict_contact_cutoffs_and_hysteresis_match_sweep():
    classifier = GaitClassifier()
    for time_s, force, contacting in (
        (0.0, 0.5, False),
        (0.1, 0.5001, True),
        (0.2, 0.1, True),
        (0.3, 0.0999, False),
        (0.4, 0.5, False),
        (0.5, 0.7, True),
    ):
        result = classifier.update(time_s, [force] * 4)
        assert classifier.new_foot_contacting.tolist() == [contacting] * 4
    assert result.num_cycles == 2


def test_minimum_touchdown_spacing_matches_sweep():
    times = (0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.12, 0.13)
    values = (0.0, 0.8, 0.0, 0.8, 0.0, 0.8, 0.0, 0.8, 0.0, 0.8)
    trace = np.repeat(np.asarray(values)[:, None], 4, axis=1)
    reference = TraceEnv(trace)
    sweep.add_gait_tracking(reference)
    classifier = GaitClassifier()
    for time_s, grf in zip(times, trace):
        reference.step()
        sweep.update_foot_contacts(reference, time_s)
        result = classifier.update(time_s, grf)
        assert result.num_cycles == len(reference.gait_cycles[0])
    assert result.num_cycles == 2


def test_last_five_cycles_replace_earlier_gait():
    trace = contact_trace([IDEAL_PHASES["Pronk"]] * 4 + [IDEAL_PHASES["Trot"]] * 8)
    result, _ = assert_summary_matches_sweep(trace)

    assert result.label == "Trot"
    assert result.num_cycles > 5
    assert result.cycles_used == 5
    assert result.concentration == pytest.approx(1.0)


def test_inconsistent_phase_timings_match_sweep_transition():
    trace = contact_trace([(offset,) * 3 for offset in (0.0, 0.2, 0.4, 0.6, 0.8)] * 3)
    result, _ = assert_summary_matches_sweep(trace)

    assert result.concentration < 0.5
    assert result.label == "Transition"


def test_fewer_than_five_cycles_remain_failed():
    trace = contact_trace(IDEAL_PHASES["Pronk"], cycles=4)
    result, results = assert_summary_matches_sweep(trace)

    assert result.num_cycles == 4
    assert all(item.label == "Failed" for item in results)
    assert not any(item.valid for item in results)


def test_stopping_retains_last_sweep_summary():
    trace = contact_trace(IDEAL_PHASES["Trot"])
    trace = np.concatenate((trace, np.zeros((200, 4))))
    result, _ = assert_summary_matches_sweep(trace)

    assert result.label == "Trot"


@pytest.mark.parametrize(
    ("phase", "label"),
    [(0.299, "Pronk"), (0.3, "Pronk"), (0.301, "Transition")],
)
def test_distance_cutoff_is_point_three_cycles(phase, label):
    result = classify_relative_phases((phase, 0.0, 0.0))

    assert result.label == label
    assert result.distance == pytest.approx(phase)


def test_phase_distance_wraps_at_one_cycle():
    result = classify_relative_phases((0.98, 0.0, 0.0))

    assert result.label == "Pronk"
    assert result.distance == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("concentration", "label"), [(0.499, "Transition"), (0.5, "Pronk")]
)
def test_concentration_cutoff_matches_sweep(concentration, label):
    result = classify_relative_phases((0.0, 0.0, 0.0), concentration=concentration)

    assert result.label == label


def test_failed_has_priority_over_transition():
    result = classify_relative_phases((0.3, 0.3, 0.3), concentration=0.0, num_cycles=4)

    assert result.label == "Failed"
    assert not result.valid


def test_reset_discards_contacts_and_cycles_and_allows_clock_restart():
    classifier, results = feed_classifier(contact_trace(IDEAL_PHASES["Trot"]))
    assert results[-1].valid

    classifier.reset()
    result = classifier.update(0.0, [0.0] * 4)

    assert result.label == "Failed"
    assert not result.valid
    assert result.num_cycles == 0
    assert classifier.gait_cycles == []
    assert classifier.foot_contact_times.tolist() == [0.0] * 4


@pytest.mark.parametrize("timestamp", [0.0, -1.0, math.nan, math.inf])
def test_invalid_or_nonincreasing_time_is_rejected(timestamp):
    classifier = GaitClassifier()
    classifier.update(0.0, [0.0] * 4)

    with pytest.raises(ValueError):
        classifier.update(timestamp, [0.0] * 4)


@pytest.mark.parametrize(
    "grf",
    [
        [0.0] * 3,
        [0.0] * 5,
        [-0.1, 0.0, 0.0, 0.0],
        [1.1, 0.0, 0.0, 0.0],
        [math.nan, 0.0, 0.0, 0.0],
        [math.inf, 0.0, 0.0, 0.0],
    ],
)
def test_invalid_normalized_grf_is_rejected(grf):
    with pytest.raises(ValueError):
        GaitClassifier().update(0.0, grf)
