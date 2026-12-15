"""Playback exits release the viewer and backend without requiring a GUI."""

from types import SimpleNamespace

import pytest

from scripts import play as driver


@pytest.mark.parametrize("stage", ["setup_viewer", "play"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_main_closes_resources_after_interruption_or_error(monkeypatch, stage, error):
    closed = []
    viewer = SimpleNamespace(close=lambda: closed.append("viewer"))
    backend = SimpleNamespace(_viewer=viewer, close=lambda: closed.append("backend"))
    env = SimpleNamespace(_backend=backend)
    monkeypatch.setattr(driver, "setup", lambda args: (env, object()))
    monkeypatch.setattr(driver, "setup_viewer", lambda *args: None)
    monkeypatch.setattr(driver, "play", lambda *args: None)

    def interrupt(*args):
        raise error("interrupted playback")

    monkeypatch.setattr(driver, stage, interrupt)
    if error is RuntimeError:
        with pytest.raises(RuntimeError, match="interrupted playback"):
            driver.main(["--task", "go2_osc"])
    else:
        driver.main(["--task", "go2_osc"])

    assert closed == ["viewer", "backend"]


@pytest.mark.parametrize("has_viewer", [False, True])
def test_main_closes_resources_after_normal_completion(monkeypatch, has_viewer):
    closed = []
    viewer = (
        SimpleNamespace(close=lambda: closed.append("viewer")) if has_viewer else None
    )
    env = SimpleNamespace(
        _backend=SimpleNamespace(_viewer=viewer, close=lambda: closed.append("backend"))
    )
    monkeypatch.setattr(driver, "setup", lambda args: (env, object()))
    monkeypatch.setattr(driver, "setup_viewer", lambda *args: None)
    monkeypatch.setattr(driver, "play", lambda *args: None)

    driver.main(["--task", "go2_osc"])

    assert closed == (["viewer", "backend"] if has_viewer else ["backend"])


def test_play_stops_when_viewer_window_closes(monkeypatch):
    steps = []
    # Window closing does not need a robot's foot-contact buffers.
    monkeypatch.setattr(driver, "update_foot_contacts", lambda *_args: None)
    viewer = SimpleNamespace(is_running=lambda: not steps)
    env = SimpleNamespace(
        max_episode_length=100,
        _backend=SimpleNamespace(_viewer=viewer),
        step=lambda: steps.append(1),
        check_exit=lambda: None,
    )
    runner = SimpleNamespace(
        actor_cfg={"actions": ["target"], "disable_actions": False},
        get_inference_actions=lambda: None,
        set_actions=lambda *args: None,
    )

    driver.play(env, runner)

    assert len(steps) == 1
