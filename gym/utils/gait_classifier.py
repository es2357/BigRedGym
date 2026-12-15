"""Classify normalized foot contacts using the gain sweep's gait rules.

Inputs are ordered FR, FL, RR, RL. Relative phases are FL, RR, RL versus FR,
measured in cycle fractions. Contact detection, cycle timing, circular means,
and classification follow scripts/measure_gains_responses.py.
"""

from dataclasses import dataclass, field, replace
import math
from typing import Sequence

import torch


LEG_NAMES = ("FR", "FL", "RR", "RL")
GAIT_OFFSETS = {
    "Trot": (0.5, 0.5, 0.0),
    "Pace": (0.5, 0.0, 0.5),
    "Bound": (0.0, 0.5, 0.5),
    "Pronk": (0.0, 0.0, 0.0),
}
GAIT_ORDER = list(GAIT_OFFSETS)
GAIT_SIMILARITY_THRESHOLD = 0.3
GAIT_CONCENTRATION_THRESHOLD = 0.5
MIN_GAIT_CYCLES = 5


@dataclass(frozen=True)
class GaitResult:
    """One classification; relative phases and distances use cycle fractions."""

    label: str
    relative_phases: tuple[float, float, float] | None = None
    nearest_gait: str | None = None
    distance: float | None = None
    distances: dict[str, float] = field(default_factory=dict)
    time_s: float | None = None
    cycle_period_s: float | None = None
    cycles_used: int = 0
    reason: str | None = None
    concentration: float = 0.0
    num_cycles: int = 0

    @property
    def valid(self) -> bool:
        """Failed windows do not have enough cycles for a valid gait label."""
        return self.nearest_gait is not None and self.label != "Failed"


def classify_relative_phases(
    relative_phases: Sequence[float], concentration: float = 1.0, num_cycles: int = 5
) -> GaitResult:
    """Compare averaged cycle fractions with the sweep's four gait templates."""
    phases = torch.as_tensor(relative_phases, dtype=torch.float32, device="cpu")
    if phases.shape != (3,) or not torch.isfinite(phases).all():
        raise ValueError("relative_phases must contain three finite cycle fractions")
    concentration = float(concentration)
    if not math.isfinite(concentration) or not 0 <= concentration <= 1:
        raise ValueError("concentration must be finite and between zero and one")
    if not math.isfinite(num_cycles) or num_cycles < 0 or int(num_cycles) != num_cycles:
        raise ValueError("num_cycles must be a nonnegative integer")
    num_cycles = int(num_cycles)

    distances = []
    for ideal_phases in GAIT_OFFSETS.values():
        ideal = torch.tensor(ideal_phases, dtype=torch.float32)
        min_angles = torch.minimum(phases, ideal)
        max_angles = torch.maximum(phases, ideal)
        delta = max_angles - min_angles
        diff = torch.minimum(torch.abs(1.0 - delta), delta)
        distances.append(torch.sqrt(torch.sum(torch.pow(diff, 2))))

    nearest_distance, nearest_index = torch.min(torch.stack(distances), dim=0)
    nearest_gait = GAIT_ORDER[int(nearest_index)]
    label = nearest_gait
    # Compare float32 tensors, as the sweep does at its threshold boundaries.
    if nearest_distance > GAIT_SIMILARITY_THRESHOLD:
        label = "Transition"
    if torch.tensor(concentration, dtype=torch.float32) < GAIT_CONCENTRATION_THRESHOLD:
        label = "Transition"
    reason = None
    if num_cycles < MIN_GAIT_CYCLES:
        label = "Failed"
        reason = f"Completed cycles: {num_cycles} / {MIN_GAIT_CYCLES}"

    return GaitResult(
        label=label,
        relative_phases=tuple(phases.tolist()),
        nearest_gait=nearest_gait,
        distance=float(nearest_distance),
        distances={name: float(value) for name, value in zip(GAIT_ORDER, distances)},
        cycles_used=min(num_cycles, 5),
        reason=reason,
        concentration=concentration,
        num_cycles=num_cycles,
    )


class GaitClassifier:
    """Track one robot from body-weight-normalized, clipped GRF magnitudes.

    Force inputs must be FR, FL, RR, RL values in [0, 1]. Uprightness is the
    gravity-vector dot product used in the sweep; only values above zero count.
    """

    def __init__(
        self,
        *,
        contact_on: float = 0.5,
        contact_off: float = 0.1,
        min_touch_time: float = 0.05,
    ):
        if not 0 <= contact_off < contact_on <= 1:
            raise ValueError(
                "normalized contact cutoffs must satisfy 0 <= off < on <= 1"
            )
        if not 0 < min_touch_time < math.inf:
            raise ValueError("min_touch_time must be finite and positive")
        self.contact_on = contact_on
        self.contact_off = contact_off
        self.min_touch_time = min_touch_time
        self.reset()

    def reset(self):
        """Clear the same contact and cycle buffers initialized by the sweep."""
        self.old_foot_contacting = torch.zeros(4, dtype=torch.bool)
        self.new_foot_contacting = torch.zeros(4, dtype=torch.bool)
        self.recent_foot_contacts = torch.zeros(4, dtype=torch.bool)
        self.last_foot_contact_times = torch.zeros(4)
        self.foot_contact_times = torch.zeros(4)
        self.gait_cycles = []
        self.gait_durations = []
        self._last_sample_time = None
        self.result = self._summarize(None)

    def update(
        self, time_s: float, foot_grf: Sequence[float], upright: float = 1.0
    ) -> GaitResult:
        """Update from normalized contacts and a strictly increasing timestamp."""
        time_s = float(time_s)
        if not math.isfinite(time_s):
            raise ValueError("time_s must be finite")
        if self._last_sample_time is not None and time_s <= self._last_sample_time:
            raise ValueError("time_s must increase strictly; call reset for a new run")
        forces = torch.as_tensor(foot_grf, dtype=torch.float32, device="cpu")
        if (
            forces.shape != (4,)
            or not torch.isfinite(forces).all()
            or (forces < 0).any()
            or (forces > 1).any()
        ):
            raise ValueError(
                "foot_grf must contain four finite normalized values in [0, 1]"
            )
        upright = float(upright)
        if not math.isfinite(upright):
            raise ValueError("upright must be finite")
        self._last_sample_time = time_s

        # Keep contact when the force lies between the on and off cutoffs.
        self.new_foot_contacting = self.new_foot_contacting | (forces > self.contact_on)
        self.new_foot_contacting = self.new_foot_contacting & ~(
            forces < self.contact_off
        )
        self.recent_foot_contacts = self.new_foot_contacting & ~self.old_foot_contacting
        self.recent_foot_contacts[
            (time_s - self.foot_contact_times) < self.min_touch_time
        ] = False
        self.last_foot_contact_times.copy_(self.foot_contact_times)
        self.foot_contact_times[self.recent_foot_contacts] = time_s

        # FR closes the cycle; use the latest partner touchdowns as in the sweep.
        if upright > 0 and self.recent_foot_contacts[0]:
            cycle_duration = time_s - self.last_foot_contact_times[0]
            gait_offsets = (
                self.foot_contact_times[1:] - self.last_foot_contact_times[0]
            ) / cycle_duration
            if not (gait_offsets < 0).any():
                self.gait_cycles.append(tuple(gait_offsets.unbind()))
                self.gait_durations.append(cycle_duration)
                self.result = self._summarize(time_s)

        self.old_foot_contacting.copy_(self.new_foot_contacting)
        if self.result.time_s is None:
            self.result = replace(self.result, time_s=time_s)
        return self.result

    def _summarize(self, time_s):
        """Circularly average the last five cycles and apply the sweep labels."""
        final_gait = torch.zeros(3)
        final_concentration = torch.zeros(3)
        cycle_period = torch.tensor(0.0)
        num_cycles = min(len(self.gait_cycles), 5)
        if num_cycles:
            for leg in range(3):
                sin_mean = (
                    sum(
                        math.sin(2 * math.pi * self.gait_cycles[-i][leg])
                        for i in range(1, num_cycles + 1)
                    )
                    / num_cycles
                )
                cos_mean = (
                    sum(
                        math.cos(2 * math.pi * self.gait_cycles[-i][leg])
                        for i in range(1, num_cycles + 1)
                    )
                    / num_cycles
                )
                final_gait[leg] = (math.atan2(sin_mean, cos_mean) % (2 * math.pi)) / (
                    2 * math.pi
                )
                final_concentration[leg] = math.hypot(sin_mean, cos_mean)
            cycle_period = (
                sum(self.gait_durations[-i] for i in range(1, num_cycles + 1))
                / num_cycles
            )

        concentration = float(final_concentration.sum() / 3)
        result = classify_relative_phases(
            final_gait, concentration=concentration, num_cycles=len(self.gait_cycles)
        )
        return replace(result, time_s=time_s, cycle_period_s=float(cycle_period))
