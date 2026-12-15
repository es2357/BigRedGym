"""Check playback sampling and classifier history across episode boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gym.utils.gait_classifier import GaitResult
from scripts import classify_gait as driver


class FakeEnv:
    LEG_NAMES = ("RL", "FL", "FR", "RR")

    def __init__(self, on_step=None, viewer=None):
        names = ("RL_foot", "FL_foot", "trunk", "FR_foot", "RR_foot")
        self.robot_layout = SimpleNamespace(
            body_indices=lambda requested: [names.index(name) for name in requested]
        )
        self.device = "cpu"
        self.dt = 0.1
        self.common_step_counter = 0
        self.episode_length_buf = torch.tensor([10])
        self.terminated = torch.tensor([False])
        self.timed_out = torch.tensor([False])
        self.exit = False
        self.commands = torch.tensor([[1.0, 0.0, 0.0]])
        self.cfg = SimpleNamespace(
            control=SimpleNamespace(
                stiffness={"hip": 20.0, "thigh": 20.0, "calf": 20.0},
                damping={"hip": 0.5, "thigh": 0.5, "calf": 0.5},
            )
        )
        self.p_gains = torch.full((1, 12), 20.0)
        self.d_gains = torch.full((1, 12), 0.5)
        self.contact_forces = torch.zeros(1, len(names), 3)
        self.contact_forces[0, 3] = torch.tensor([3.0, 4.0, 0.0])
        self.contact_forces[0, [1, 4, 0], 2] = torch.tensor([12.0, 13.0, 14.0])
        self.grf = torch.tensor([[0.14, 0.12, 0.05, 0.13]])
        self.gravity_vec = torch.tensor([[0.0, 0.0, -1.0]])
        self.projected_gravity = torch.tensor([[0.0, 0.0, -0.75]])
        self._backend = SimpleNamespace(
            _viewer=viewer, _viewer_overlay_fn=object(), close=lambda: None
        )
        self.on_step = on_step

    def step(self):
        self.common_step_counter += 1
        self.episode_length_buf += 1
        self.terminated.zero_()
        self.timed_out.zero_()
        if self.on_step:
            self.on_step(self)


class FakeRunner:
    actor_cfg = {"actions": ["target"], "disable_actions": False}

    def __init__(self, env):
        self.env = env
        self.action_calls = 0

    def get_inference_actions(self):
        return torch.zeros(1, 12)

    def set_actions(self, *_args):
        self.action_calls += 1

    def reset_envs(self):
        if bool(self.env.terminated[0] | self.env.timed_out[0]):
            self.env.episode_length_buf.zero_()


class RecordingClassifier:
    def __init__(self, **kwargs):
        self.cutoffs = kwargs
        self.updates = []
        self.resets = 0
        self.samples = 0
        self.result = GaitResult("Failed", reason="Completed cycles: 0 / 5")

    def reset(self):
        self.resets += 1
        self.samples = 0
        self.result = GaitResult("Failed", reason="Completed cycles: 0 / 5")

    def update(self, time_s, grf, upright=1.0):
        self.updates.append((time_s, grf.clone(), self.resets, upright))
        self.samples += 1
        if self.samples < 2:
            self.result = GaitResult("Failed", time_s=time_s)
            return self.result
        return GaitResult(
            "Trot",
            relative_phases=(0.5, 0.5, 0.0),
            nearest_gait="Trot",
            distance=0.0,
            time_s=time_s,
            cycles_used=5,
            concentration=1.0,
        )


@pytest.fixture
def classifier(monkeypatch):
    instance = RecordingClassifier(contact_on=0.5, contact_off=0.1)
    monkeypatch.setattr(driver, "GaitClassifier", lambda **kwargs: instance)
    return instance


def _run(env, duration=0.4):
    args = SimpleNamespace(contact_on=0.5, contact_off=0.1, duration=duration)
    runner = FakeRunner(env)
    return driver.classify(env, runner, args), runner


def test_sampling_uses_named_normalized_grf_and_sweep_timestamps(classifier):
    result, runner = _run(FakeEnv(), duration=0.3)

    assert result.valid
    assert runner.action_calls == 3
    assert [row[0] for row in classifier.updates] == pytest.approx([0, 0.1, 0.2])
    for _, grf, _, upright in classifier.updates:
        # These differ from FakeEnv.contact_forces: raw newtons must be ignored.
        np.testing.assert_allclose(grf, [0.05, 0.12, 0.13, 0.14])
        assert upright == pytest.approx(0.75)


def test_asymmetric_footfalls_use_front_right_reference():
    # A one-second gait with distinct touchdown offsets from FR. Symmetric
    # templates alone cannot distinguish the FR reference from a mirrored one.
    touchdown_offsets = {"FR": 0, "FL": 3, "RR": 4, "RL": 1}

    def contacts_at_step(env):
        env.grf.zero_()
        if env.common_step_counter < 10:
            return
        cycle_step = (env.common_step_counter - 10) % 10
        for name, offset in touchdown_offsets.items():
            if cycle_step == offset:
                index = env.LEG_NAMES.index(name)
                env.grf[0, index] = 0.8

    env = FakeEnv(on_step=contacts_at_step)
    env.grf.zero_()
    result, _ = _run(env, duration=6.0)

    assert result.valid
    assert result.label == "Trot"
    assert result.relative_phases == pytest.approx([0.3, 0.4, 0.1], abs=2e-6)
    assert result.cycle_period_s == pytest.approx(1.0)
    assert result.cycles_used == 5
    assert result.num_cycles == 6
    assert result.time_s == pytest.approx(5.9)
    assert "RPD (FL, RR, RL relative to FR) [cycles]:" in driver.format_result(result)


def test_counter_rewind_clears_manual_reset_history(classifier):
    def reset_at_second_step(env):
        if env.common_step_counter == 2:
            env.episode_length_buf.zero_()

    _run(FakeEnv(on_step=reset_at_second_step))

    assert classifier.resets == 1
    assert [row[2] for row in classifier.updates] == [0, 1, 1, 1]
    assert [row[0] for row in classifier.updates] == pytest.approx([0, 0, 0.1, 0.2])


@pytest.mark.parametrize("flag", ["terminated", "timed_out"])
def test_episode_end_skips_failed_contacts_and_clears_history(classifier, flag, capsys):
    def end_second_step(env):
        if env.common_step_counter == 2:
            getattr(env, flag).fill_(True)

    _run(FakeEnv(on_step=end_second_step))

    assert classifier.resets == 1
    assert [row[0] for row in classifier.updates] == pytest.approx([0, 0, 0.1])
    assert [row[2] for row in classifier.updates] == [0, 1, 1]
    assert "Gait: Resetting" in capsys.readouterr().out


def test_closed_viewer_stops_without_replacing_overlay(classifier):
    texts = []
    viewer = SimpleNamespace(is_running=lambda: False, set_texts=texts.append)
    env = FakeEnv(viewer=viewer)
    overlay = env._backend._viewer_overlay_fn

    _, runner = _run(env)

    assert runner.action_calls == 0
    assert env._backend._viewer_overlay_fn is overlay
    assert texts


def test_main_preserves_commands_when_keyboard_setup_changes_them(monkeypatch):
    env = FakeEnv()
    expected = env.commands.clone()
    observed = []
    monkeypatch.setattr(driver, "setup", lambda args: (env, FakeRunner(env)))
    monkeypatch.setattr(driver, "setup_viewer", lambda env, args: env.commands.zero_())
    monkeypatch.setattr(
        driver,
        "classify",
        lambda env, runner, args: observed.append(env.commands.clone()),
    )

    driver.main(["--task", "go2_osc", "--headless"])

    torch.testing.assert_close(observed[0], expected)


def test_cli_keeps_playback_flags():
    args = driver.get_args(
        [
            "--task",
            "go2_osc",
            "--headless",
            "--load_run",
            "saved",
            "--checkpoint",
            "2000",
        ]
    )

    assert args.num_envs == 1
    assert args.duration == 30
    assert (args.contact_on, args.contact_off) == (0.5, 0.1)
    assert args.headless
    assert args.load_run == "saved"
    assert args.checkpoint == 2000


@pytest.mark.parametrize(
    "options",
    [
        ["--duration", "nan"],
        ["--duration", "0"],
        ["--num_envs", "0"],
        ["--contact_on", "2", "--contact_off", "5"],
        ["--contact_on", "inf"],
        ["--contact_on", "1.1"],
    ],
)
def test_cli_rejects_invalid_sampling_options(options):
    with pytest.raises(SystemExit):
        driver.get_args(["--task", "go2_osc", *options])


def test_training_gains_come_from_loaded_checkpoint_snapshot(monkeypatch, tmp_path):
    checkpoint = tmp_path / "misleading_kp1_kd99" / "model_2000.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    calls = []

    def load_saved_config(task, run_dir):
        calls.append((task, run_dir))
        return SimpleNamespace(
            control=SimpleNamespace(
                stiffness={"hip": 30.0, "thigh": 30.0, "calf": 30.0},
                damping={"hip": 4.0, "thigh": 4.0, "calf": 4.0},
            )
        ), object()

    monkeypatch.setattr(driver, "load_original_cfgs_from_run", load_saved_config)
    runner = SimpleNamespace(loaded_checkpoint_path=str(checkpoint))

    text = driver.get_training_gain_text(runner, "go2_osc")

    assert calls == [("go2_osc", checkpoint.parent)]
    assert "Trained (nominal): Kp=30 | Kd=4" in text
    assert "99" not in text


def test_gain_info_distinguishes_training_nominal_and_actual_gains():
    env = FakeEnv()
    env.cfg.control.stiffness = {"hip": 30.0, "thigh": 30.0, "calf": 30.0}
    env.cfg.control.damping = {"hip": 4.0, "thigh": 4.0, "calf": 4.0}
    env.p_gains.fill_(30.0)
    env.d_gains.fill_(2.5)

    text = driver.format_gain_info(env, "Trained (nominal): Kp=30 | Kd=4")

    assert "Trained (nominal): Kp=30 | Kd=4" in text
    assert "Run (nominal): Kp=30 | Kd=4" in text
    assert "Run (actual robot 0): Kp=30 | Kd=2.5" in text


def test_nonuniform_actual_gains_are_reported_as_joint_ranges():
    env = FakeEnv()
    env.p_gains[0] = torch.linspace(27.0, 33.0, 12)
    env.d_gains[0] = torch.linspace(2.25, 2.75, 12)

    text = driver.format_gain_info(env, "Trained (nominal): unavailable")

    actual = next(line for line in text.splitlines() if "actual robot 0" in line)
    assert "joint range" in actual
    assert all(value in actual for value in ("27", "33", "2.25", "2.75"))


@pytest.mark.parametrize("has_path", [False, True])
def test_missing_training_metadata_does_not_guess_gains(
    monkeypatch, tmp_path, has_path
):
    calls = []

    def missing_snapshot(task, run_dir):
        calls.append((task, run_dir))
        raise FileNotFoundError("saved configuration is missing")

    monkeypatch.setattr(driver, "load_original_cfgs_from_run", missing_snapshot)
    runner = SimpleNamespace()
    if has_path:
        checkpoint = tmp_path / "kp30_kd4" / "model_2000.pt"
        checkpoint.parent.mkdir()
        checkpoint.touch()
        runner.loaded_checkpoint_path = str(checkpoint)

    text = driver.get_training_gain_text(runner, "go2_osc")

    assert "unavailable" in text.lower() or "unknown" in text.lower()
    assert "Kp=30" not in text
    assert "Kd=4" not in text
    assert len(calls) == int(has_path)


def test_gain_changes_refresh_overlay_without_a_new_gait(monkeypatch, tmp_path):
    class WaitingClassifier:
        def __init__(self, **kwargs):
            self.result = GaitResult("Failed", time_s=0.0)

        def update(self, time_s, grf, upright=1.0):
            return self.result

    saved_config_calls = []

    def load_saved_config(task, run_dir):
        saved_config_calls.append((task, run_dir))
        return SimpleNamespace(
            control=SimpleNamespace(stiffness={"hip": 30.0}, damping={"hip": 4.0})
        ), object()

    def change_gains(env):
        if env.common_step_counter == 1:
            env.p_gains.fill_(30.0)
            env.d_gains.fill_(2.5)

    texts = []
    viewer = SimpleNamespace(is_running=lambda: True, set_texts=texts.append)
    env = FakeEnv(on_step=change_gains, viewer=viewer)
    runner = FakeRunner(env)
    checkpoint = tmp_path / "saved_run" / "model_2000.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    runner.loaded_checkpoint_path = str(checkpoint)
    args = SimpleNamespace(
        task="go2_osc", contact_on=0.5, contact_off=0.1, duration=0.2
    )
    monkeypatch.setattr(driver, "GaitClassifier", WaitingClassifier)
    monkeypatch.setattr(driver, "load_original_cfgs_from_run", load_saved_config)

    driver.classify(env, runner, args)

    overlays = [entry[2] for entry in texts]
    assert len(overlays) == 2
    assert all("Gait: Failed" in text for text in overlays)
    assert all("Trained (nominal): Kp=30 | Kd=4" in text for text in overlays)
    assert "Run (actual robot 0): Kp=20 | Kd=0.5" in overlays[0]
    assert "Run (actual robot 0): Kp=30 | Kd=2.5" in overlays[1]
    assert saved_config_calls == [("go2_osc", checkpoint.parent)]
