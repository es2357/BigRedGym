"""Verify the foot-load statistic without starting a physics simulator."""

from types import SimpleNamespace

import matplotlib.axes
import numpy as np
import pytest
import torch

from scripts import violin_plot as driver


class FakeEnv:
    def __init__(self):
        # Deliberately shuffled, so positional robot-body indexing is incorrect.
        names = ("RL_foot", "trunk", "FL_foot", "RR_foot", "FR_foot")
        self.robot_layout = SimpleNamespace(
            body_indices=lambda requested: [names.index(name) for name in requested]
        )
        self.num_envs = 2
        self.device = "cpu"
        self.dt = 0.5
        self.commands = torch.full((2, 3), -7.0)
        self.base_lin_vel = torch.zeros(2, 3)
        self.contact_forces = torch.zeros(2, len(names), 3)
        self.terminated = torch.zeros(2, dtype=torch.bool)
        self.timed_out = torch.zeros(2, dtype=torch.bool)
        self.exit = False
        self._backend = SimpleNamespace(
            link_mass=torch.tensor([[4.0, 6.0], [8.0, 12.0]])
        )
        self.step_count = 0
        self.commands_seen = []
        weight = 10 * 9.81
        self.trace = torch.zeros(2, 2, len(names), 3)
        # Both robots experience the same newtons but have different weights.
        self.trace[0, :, names.index("FR_foot"), 2] = 1.5 * weight
        self.trace[:, :, names.index("FL_foot"), :2] = torch.tensor(
            [0.3 * weight, 0.4 * weight]
        )
        self.trace[:, :, names.index("RR_foot"), 2] = 0.25 * weight
        self.trace[1, :, names.index("RL_foot"), 2] = 0.8 * weight

    def step(self):
        self.commands_seen.append(self.commands.clone())
        self.contact_forces.copy_(self.trace[self.step_count])
        self.base_lin_vel[:, 0] = torch.tensor(
            [0.8, 0.2] if self.step_count == 0 else [1.2, 0.4]
        )
        # A brief failure flag must remain recorded after it clears.
        self.terminated[:] = torch.tensor([False, self.step_count == 0])
        self.step_count += 1
        # Simulate another component changing commands between control steps.
        self.commands.fill_(99.0)

    def reset(self):
        raise AssertionError("A measurement trial must not restart after failure")


class FakeRunner:
    actor_cfg = {"actions": ["dof_pos_target"], "disable_actions": False}

    def get_inference_actions(self):
        return torch.zeros(2, 12)

    def set_actions(self, *_args):
        pass

    def reset_envs(self):
        raise AssertionError("Do not stitch different episodes into one trial")


def test_loads_are_clipped_then_averaged_per_robot_in_paper_foot_order():
    result = driver.collect_foot_loads(FakeEnv(), FakeRunner(), duration=1.0)

    assert driver.FOOT_NAMES == ("FR_foot", "FL_foot", "RR_foot", "RL_foot")
    assert driver.FOOT_LABELS == ("RF", "LF", "RH", "LH")
    # FR distinguishes clipping each sample from clipping the temporal mean.
    # FL distinguishes a 3D force magnitude from a vertical-force-only statistic.
    np.testing.assert_allclose(
        result["mean_loads"],
        [[0.5, 0.5, 0.25, 0.4], [0.375, 0.25, 0.125, 0.2]],
        rtol=1e-6,
    )
    np.testing.assert_allclose(result["body_weight_n"], [98.1, 196.2], rtol=1e-6)
    assert result["num_samples"] == 2
    assert result["sample_dt_s"] == pytest.approx(0.5)


def test_fixed_command_and_failed_trial_metadata_without_reset_stitching():
    env = FakeEnv()
    result = driver.collect_foot_loads(env, FakeRunner(), duration=1.0, speed=1.5)

    assert env.step_count == 2
    for commands in env.commands_seen:
        torch.testing.assert_close(commands, torch.tensor([[1.5, 0, 0]] * 2))
    assert np.isnan(result["first_failure_s"][0])
    assert result["first_failure_s"][1] == pytest.approx(0.5)
    # The failed robot still contributes its whole, uninterrupted trial.
    assert result["mean_loads"].shape == (2, 4)
    assert result["mean_loads"][1, 0] == pytest.approx(0.375)
    np.testing.assert_allclose(result["mean_forward_speed_m_s"], [1.0, 0.3])


def test_infinite_force_is_not_hidden_by_clipping():
    env = FakeEnv()
    env.trace[0, 0, 4, 2] = float("inf")

    with pytest.raises(RuntimeError, match="nonfinite foot forces"):
        driver.collect_foot_loads(env, FakeRunner(), duration=1.0)


def test_plot_saves_four_labeled_foot_distributions(tmp_path, monkeypatch):
    axes_seen = []
    bodies_seen = []
    original = matplotlib.axes.Axes.violinplot

    def record_violins(axis, *args, **kwargs):
        artists = original(axis, *args, **kwargs)
        axes_seen.append(axis)
        bodies_seen.extend(artists["bodies"])
        return artists

    monkeypatch.setattr(matplotlib.axes.Axes, "violinplot", record_violins)
    means = np.array(
        [
            [0.10, 0.20, 0.30, 0.40],
            [0.12, 0.22, 0.32, 0.42],
            [0.08, 0.18, 0.28, 0.38],
            [0.11, 0.21, 0.31, 0.41],
            [0.09, 0.19, 0.29, 0.39],
        ]
    )
    output = tmp_path / "foot_loads.png"
    driver.plot_foot_loads(means, output, duration=10.0)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert len(bodies_seen) == 4
    axis = axes_seen[0]
    assert [tick.get_text() for tick in axis.get_xticklabels()] == ["111"]
    legend_labels = [text.get_text() for text in axis.get_legend().get_texts()]
    assert legend_labels == ["RF", "LF", "RH", "LH"]


def test_cli_defaults_match_one_orc111_condition():
    args = driver.get_args([])

    assert args.task == "go2_osc"
    assert args.num_envs == 50
    assert args.duration == 10.0
    assert args.speed == 1.0
    assert args.original_cfg


@pytest.mark.parametrize(
    "options",
    [
        ["--duration", "0"],
        ["--duration", "nan"],
        ["--duration", "inf"],
        ["--speed", "-1"],
        ["--speed", "nan"],
        ["--speed", "inf"],
        ["--num_envs", "1"],
    ],
)
def test_cli_rejects_invalid_measurement_conditions(options):
    with pytest.raises(SystemExit):
        driver.get_args(options)
