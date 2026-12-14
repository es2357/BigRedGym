"""Batch sweeps isolate child outputs and preserve completed plots on failure."""

import json
from pathlib import Path
import subprocess
import textwrap

import pytest

from scripts import mega_sweep as driver


@pytest.fixture
def fake_sweep(tmp_path, monkeypatch):
    script = tmp_path / "fake_sweep.py"
    script.write_text(
        textwrap.dedent(
            """
            import argparse
            import json
            from pathlib import Path

            parser = argparse.ArgumentParser()
            parser.add_argument("--load_run", required=True)
            args, _ = parser.parse_known_args()
            payload = json.dumps({"run": args.load_run, "cwd": str(Path.cwd())})
            Path("displacement_mean.png").write_text(payload)
            if args.load_run == "failed_run":
                Path("diagnostic.txt").write_text("partial sweep retained")
                raise SystemExit(7)
            Path("final_gait_distribution.png").write_text(payload)
            Path("not_a_plot.txt").write_text("do not publish")
            """
        )
    )
    monkeypatch.setattr(driver, "SWEEP_SCRIPT", script)
    return script


def test_each_policy_publishes_labeled_plots_from_its_own_directory(
    fake_sweep, tmp_path
):
    output_dir = tmp_path / "published"
    output_dir.mkdir()
    unrelated = output_dir / "unrelated.png"
    unrelated.write_bytes(b"existing output")
    args = driver.parse_args(["--device", "cpu", "--output-dir", str(output_dir)])
    policies = (
        driver.Policy("kp20_kd0_5", "experiment", "first_run", 2025),
        driver.Policy("kp40_kd3", "experiment", "second_run", 2000),
    )
    child_directories = []

    for policy in policies:
        results = driver.run_policy(policy, args)
        assert {path.name for path in results} == {
            f"displacement_mean_{policy.label}.png",
            f"final_gait_distribution_{policy.label}.png",
        }
        for result in results:
            assert result.parent.resolve() == output_dir.resolve()
            payload = json.loads(result.read_text())
            assert payload["run"] == policy.run
            child_dir = Path(payload["cwd"])
            assert child_dir != output_dir.resolve()
            assert child_dir.is_relative_to(output_dir.resolve())
            child_directories.append(child_dir)

    assert child_directories[0] != child_directories[2]
    assert unrelated.read_bytes() == b"existing output"
    assert len(list(output_dir.glob("*.png"))) == 5
    assert not (output_dir / "not_a_plot.txt").exists()


def test_failed_policy_preserves_published_plots_and_partial_sweep(
    fake_sweep, tmp_path
):
    output_dir = tmp_path / "published"
    output_dir.mkdir()
    previous = {
        "final_gait_distribution_kp20_kd0_5.png": b"completed earlier policy",
        "displacement_mean_kp30_kd4.png": b"completed previous run",
    }
    for name, contents in previous.items():
        (output_dir / name).write_bytes(contents)
    args = driver.parse_args(["--device", "cpu", "--output-dir", str(output_dir)])
    policy = driver.Policy("kp30_kd4", "experiment", "failed_run", 2000)

    with pytest.raises(subprocess.CalledProcessError) as error:
        driver.run_policy(policy, args)

    assert error.value.returncode == 7
    assert {path.name for path in output_dir.glob("*.png")} == set(previous)
    for name, contents in previous.items():
        assert (output_dir / name).read_bytes() == contents
    diagnostics = list(output_dir.rglob("diagnostic.txt"))
    assert len(diagnostics) == 1
    assert diagnostics[0].read_text() == "partial sweep retained"
    partial = diagnostics[0].parent / "displacement_mean.png"
    assert json.loads(partial.read_text())["run"] == "failed_run"
