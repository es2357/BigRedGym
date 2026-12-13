"""Identify gaits from foot contacts: detect steps, measure phases, compare gaits.

Force inputs are ordered (FR, FL, RR, RL), with FR as the reference foot.
Relative phases are (FL, RR, RL) versus FR, in radians (the paper's LF, RH,
LH versus RF convention):
https://arxiv.org/html/2402.08662v2#S2.SS1.

The last two FR cycles are averaged before comparing with the ideal gaits.
Wrapped distances and circular means are implementation choices. Results update
each cycle; the paper samples every five seconds. The distance cutoff is 2.
"""

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np


# Classifier input order: reference foot, then the three relative-phase feet.
LEG_NAMES = ("FR", "FL", "RR", "RL")
# Each tuple gives FL, RR, RL timing: 0 = together with FR; pi = half a cycle later.
# math.tau is 2*pi radians, or one full cycle.
GAIT_PHASES = {
    "Trot": (math.pi, math.pi, 0.0),
    "Pace": (math.pi, 0.0, math.pi),
    "Bound": (0.0, math.pi, math.pi),
    "Pronk": (0.0, 0.0, 0.0),
}
GAIT_DISTANCE_THRESHOLD = 2.0


@dataclass(frozen=True)
class GaitResult:
    """Store one result; dataclass creates its constructor from the fields below.

    Relative phases are (FL, RR, RL) versus FR, in radians. None means unavailable.
    """

    label: str
    relative_phases: tuple[float, float, float] | None = None
    nearest_gait: str | None = None
    distance: float | None = None
    distances: dict[str, float] = field(default_factory=dict)
    time_s: float | None = None
    cycle_period_s: float | None = None
    cycles_used: int = 0
    reason: str | None = None

    @property
    def valid(self) -> bool:
        """True when there were enough steps to compare gaits, even for Transition."""
        return self.nearest_gait is not None


def classify_relative_phases(relative_phases: Sequence[float]) -> GaitResult:
    """Classify averaged (FL, RR, RL) phases relative to FR, in radians.

    Angles wrap at 2*pi. Distances above 2 are classified as Transition.
    """
    phases = np.asarray(relative_phases, dtype=np.float64)
    if phases.shape != (3,) or not np.isfinite(phases).all():
        raise ValueError("relative_phases must contain three finite angles")
    phases = phases % math.tau
    distances = {}
    nearest_gait = None
    nearest_distance = math.inf
    for gait_name, ideal_phases in GAIT_PHASES.items():
        # Use the shorter way around the circle: 0 and 2*pi are the same phase.
        phase_errors = (phases - ideal_phases + math.pi) % math.tau - math.pi
        # Combine the three phase errors into one distance; smaller is closer.
        distance = float(np.linalg.norm(phase_errors))
        distances[gait_name] = distance
        if distance < nearest_distance:
            nearest_gait = gait_name
            nearest_distance = distance

    label = nearest_gait
    if nearest_distance > GAIT_DISTANCE_THRESHOLD:
        label = "Transition"
    return GaitResult(
        label=label,
        relative_phases=tuple(phases.tolist()),
        nearest_gait=nearest_gait,
        distance=nearest_distance,
        distances=distances,
    )


class GaitClassifier:
    """Track one robot from FR, FL, RR, RL force magnitudes in newtons.

    Choose contact_on/off from measured traces. Cycle bounds reject rapid FR
    contact chatter and expire stale results. These are engineering settings.

    Sample at physics or control frequency. Three observed FR touchdowns provide
    two cycles; missing partner steps invalidate the window. Reset each episode.
    """

    def __init__(
        self,
        *,
        contact_on: float,
        contact_off: float,
        min_cycle_s: float = 0.1,
        max_cycle_s: float = 2.0,
    ):
        if not 0 <= contact_off < contact_on < math.inf:
            raise ValueError("contact cutoffs must satisfy 0 <= off < on")
        if not 0 < min_cycle_s < max_cycle_s < math.inf:
            raise ValueError("cycle bounds must satisfy 0 < min < max")
        self.contact_on = contact_on
        self.contact_off = contact_off
        self.min_cycle_s = min_cycle_s
        self.max_cycle_s = max_cycle_s
        self.reset()

    def reset(self):
        """Clear contact and cycle history."""
        self._feet_in_contact = None
        self._last_sample_time = None
        self._first_sample_time = None
        self._last_touchdown_time = None
        self._cycle_start_time = None
        self._touchdown_history = [[], [], []]  # FL, RR, RL; FR defines the cycle.
        self._clear_window()
        self.result = GaitResult("Collecting cycles")

    def _clear_window(self):
        """Discard the cycles being averaged, but keep recent touchdown events."""
        self._previous_touchdowns = None
        self._previous_phase_offsets = None
        self._recent_cycle_phases = []
        self._recent_cycle_periods = []

    def _status(self, label, time_s, reason=None):
        """Describe why a gait cannot yet be identified."""
        average_period = None
        if self._recent_cycle_periods:
            average_period = float(np.mean(self._recent_cycle_periods))
        return GaitResult(
            label,
            time_s=time_s,
            cycle_period_s=average_period,
            cycles_used=len(self._recent_cycle_phases),
            reason=reason,
        )

    def _find_touchdowns(self, forces):
        """A touchdown is a change from no contact to contact."""
        touchdowns = [False, False, False, False]
        for leg in range(4):
            was_in_contact = self._feet_in_contact[leg]
            # Separate on/off cutoffs stop a noisy force from toggling contact.
            if was_in_contact:
                is_in_contact = forces[leg] > self.contact_off
            else:
                is_in_contact = forces[leg] >= self.contact_on
            touchdowns[leg] = is_in_contact and not was_in_contact
            self._feet_in_contact[leg] = is_in_contact
        return touchdowns

    def update(self, time_s: float, foot_forces: Sequence[float]) -> GaitResult:
        """Update from FR, FL, RR, RL forces and an increasing timestamp.

        result.time_s records the last classification update. Initial contacts
        do not count as touchdowns; no stepping does not imply standing.
        """
        time_s = float(time_s)
        if not math.isfinite(time_s):
            raise ValueError("time_s must be finite")
        if self._last_sample_time is not None and time_s <= self._last_sample_time:
            raise ValueError("time_s must increase strictly; call reset for a new run")
        forces = np.asarray(foot_forces, dtype=np.float64)
        if forces.shape != (4,) or not np.isfinite(forces).all() or (forces < 0).any():
            raise ValueError("foot_forces must be four finite, nonnegative magnitudes")
        self._last_sample_time = time_s

        if self._feet_in_contact is None:
            # Feet already on the ground at startup have not just touched down.
            self._feet_in_contact = (forces >= self.contact_on).tolist()
            self._first_sample_time = time_s
            self._last_touchdown_time = time_s
            self.result = self._status("Collecting cycles", time_s)
            return self.result

        touchdowns = self._find_touchdowns(forces)
        if any(touchdowns):
            self._last_touchdown_time = time_s

        # Record simultaneous partner touchdowns before closing the FR cycle.
        for partner in range(3):
            history = self._touchdown_history[partner]
            if touchdowns[partner + 1]:
                history.append(time_s)
            while history and history[0] < time_s - 3 * self.max_cycle_s:
                history.pop(0)

        # Forget the old gait if FR has gone too long without a new step.
        if (
            self._cycle_start_time is not None
            and time_s - self._cycle_start_time > self.max_cycle_s
        ):
            self._clear_window()
            self._cycle_start_time = None

        # Each FR touchdown closes one cycle and starts the next.
        if touchdowns[0]:
            if self._cycle_start_time is None:
                self._cycle_start_time = time_s
                self.result = self._status("Collecting cycles", time_s)
            elif time_s - self._cycle_start_time >= self.min_cycle_s:
                self.result = self._finish_cycle(time_s)
                self._cycle_start_time = time_s
        elif (
            self._cycle_start_time is None
            and time_s - self._first_sample_time >= self.max_cycle_s
        ):
            label = "Insufficient stepping data"
            if time_s - self._last_touchdown_time >= self.max_cycle_s:
                label = "No stepping"
            self.result = self._status(label, time_s)
        return self.result

    def _match_touchdown(self, partner, period):
        """Find this foot's next touchdown near its previous phase in the cycle."""
        expected_offset = 0.0
        if self._previous_phase_offsets is not None:
            expected_offset = self._previous_phase_offsets[partner]
        expected_time = self._cycle_start_time + expected_offset * period

        best_touchdown = None
        smallest_error = math.inf
        for touchdown_time in self._touchdown_history[partner]:
            if self._previous_touchdowns is not None:
                if touchdown_time <= self._previous_touchdowns[partner]:
                    continue  # Do not reuse the same step in two cycles.
            error = abs(touchdown_time - expected_time)
            # Half a cycle allows a nearly simultaneous step just before FR.
            if error <= period / 2 + 1e-9 and error < smallest_error:
                best_touchdown = touchdown_time
                smallest_error = error
        return best_touchdown

    def _finish_cycle(self, end_s):
        period = end_s - self._cycle_start_time
        matched_touchdowns = []
        for partner in range(3):
            touchdown_time = self._match_touchdown(partner, period)
            if touchdown_time is None:
                self._clear_window()
                return self._status(
                    "Insufficient stepping data",
                    end_s,
                    f"No matching {LEG_NAMES[partner + 1]} touchdown",
                )
            matched_touchdowns.append(touchdown_time)

        self._previous_touchdowns = np.asarray(matched_touchdowns)
        # Phase is a touchdown's delay after FR, divided by the FR cycle period.
        # Keep negative offsets for feet that land just before FR.
        self._previous_phase_offsets = (
            self._previous_touchdowns - self._cycle_start_time
        ) / period
        # Convert cycle fractions to radians, keeping only the latest two cycles.
        self._recent_cycle_phases.append(self._previous_phase_offsets * math.tau)
        self._recent_cycle_periods.append(period)
        self._recent_cycle_phases = self._recent_cycle_phases[-2:]
        self._recent_cycle_periods = self._recent_cycle_periods[-2:]
        if len(self._recent_cycle_phases) < 2:
            return self._status("Collecting cycles", end_s)

        # Circular averaging keeps phases near 0 and 2*pi together.
        mean_sine = np.sin(self._recent_cycle_phases).mean(axis=0)
        mean_cosine = np.cos(self._recent_cycle_phases).mean(axis=0)
        # Opposite phases cancel out, so their average would be meaningless.
        if (np.hypot(mean_sine, mean_cosine) < 1e-6).any():
            return self._status(
                "Transition", end_s, "Two-cycle phase mean is undefined"
            )
        average_phases = np.arctan2(mean_sine, mean_cosine)  # Back to angles.
        result = classify_relative_phases(average_phases)
        return GaitResult(
            label=result.label,
            relative_phases=result.relative_phases,
            nearest_gait=result.nearest_gait,
            distance=result.distance,
            distances=result.distances,
            time_s=end_s,
            cycle_period_s=float(np.mean(self._recent_cycle_periods)),
            cycles_used=2,
        )
