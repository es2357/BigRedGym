"""Reproduce ORCAgym's ORC(111) foot-load violins for one Go2Osc checkpoint.

Example (latest run and checkpoint, using its saved configuration):
    uv run --frozen scripts/violin_plot.py

Paper protocol: 50 randomized oscillator starts, 1 m/s forward, and the mean
normalized force on each foot over the entire 10-second trial, including startup.
The paper pooled 10 policies; this script evaluates one policy at a time.
https://arxiv.org/html/2402.08662v2#S4.SS1

We sample after each control step, keep the robot's trained control frequency,
and never reset during a trial. Failed trials remain in the plot and are flagged
in the CSV. Domain randomization is off by default for a nominal Go2 evaluation;
use --domain_randomization config to retain the saved training randomization.
"""

import argparse
import copy
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.utils.helpers import get_load_path, set_seed
from gym.utils.task_registry import task_registry


# Match the paper's legend. Go2 uses FR/FL/RR/RL for RF/LF/RH/LH.
FOOT_NAMES = ("FR_foot", "FL_foot", "RR_foot", "RL_foot")
FOOT_LABELS = ("RF", "LF", "RH", "LH")
FOOT_COLORS = ("blue", "orange", "green", "red")


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["go2_osc"], default="go2_osc")
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--load_run", default=None, help="Default: latest run")
    parser.add_argument("--checkpoint", type=int, default=-1, help="Default: latest")
    parser.add_argument(
        "--original_cfg",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the configuration saved with the checkpoint (default: enabled)",
    )
    parser.add_argument("--num_envs", type=int, default=50)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--speed", type=float, default=1.0, help="Forward command, m/s")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", choices=["mujoco", "vsim"], default="mujoco")
    parser.add_argument(
        "--domain_randomization", choices=["off", "config"], default="off"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="PNG path (default: violin_plot.png inside the selected run)",
    )
    args = parser.parse_args(argv)
    if args.num_envs < 2:
        parser.error("num_envs must be at least 2 to form a distribution")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    if not math.isfinite(args.speed) or args.speed < 0:
        parser.error("speed must be finite and nonnegative")
    if args.seed < -1:
        parser.error("seed must be nonnegative, or -1 to choose a random seed")
    if args.output is not None and args.output.suffix.lower() != ".png":
        parser.error("output must be a .png path")
    return args


def setup(args):
    """Load one saved policy and prepare independent, fixed-command trials."""
    import gym.envs  # noqa: F401 -- registers the available tasks.

    env_cfg, train_cfg = copy.deepcopy(
        task_registry.get_cfgs(
            args.task,
            original_cfg=args.original_cfg,
            experiment_name=args.experiment_name,
            load_run=args.load_run,
        )
    )
    experiment = args.experiment_name or train_cfg.runner.experiment_name
    run = args.load_run if args.load_run is not None else train_cfg.runner.load_run
    checkpoint = Path(get_load_path(experiment, run, args.checkpoint)).resolve()

    # Fix the command before construction, including the initial reset step.
    env_cfg.env.num_envs = args.num_envs
    env_cfg.env.episode_length_s = args.duration + 1.0
    env_cfg.init_state.reset_mode = "reset_to_basic"
    env_cfg.commands.ranges.lin_vel_x = [args.speed]
    env_cfg.commands.ranges.lin_vel_y = 0.0
    env_cfg.commands.ranges.yaw_vel = 0.0
    env_cfg.commands.var = 0.0
    env_cfg.commands.resampling_time = args.duration + 1.0
    env_cfg.push_robots.toggle = False
    apply_domain_randomization_override(env_cfg, args.domain_randomization)
    seed = set_seed(args.seed)
    env_cfg.seed = seed
    train_cfg.seed = seed
    train_cfg.runner.device = args.device
    train_cfg.runner.resume = False
    train_cfg.logging.enable_local_saving = False
    train_cfg.log_dir = None
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)

    env = task_registry.make_env(
        args.task, env_cfg, device=args.device, headless=True, backend=args.backend
    )
    try:
        runner = task_registry.make_alg_runner(env, train_cfg)
        runner.load(str(checkpoint), load_optimizer=False)
        runner.switch_to_eval()
    except (Exception, KeyboardInterrupt):
        env._backend.close()
        raise
    return env, runner, checkpoint


@torch.no_grad()
def collect_foot_loads(env, runner, duration=10.0, speed=1.0):
    """Return one time-average per robot and foot, with failed trials flagged."""
    steps = round(duration / env.dt)
    if steps < 1 or not math.isclose(steps * env.dt, duration, abs_tol=1e-8):
        raise ValueError("duration must be a positive whole number of control steps")
    feet = torch.tensor(
        env.robot_layout.body_indices(FOOT_NAMES), device=env.device, dtype=torch.long
    )
    body_weight = env._backend.link_mass.sum(dim=1) * 9.81
    if not torch.isfinite(body_weight).all() or (body_weight <= 0).any():
        raise ValueError("each robot must have a finite, positive body weight")

    total_load = torch.zeros(env.num_envs, 4, device=env.device)
    total_speed = torch.zeros(env.num_envs, device=env.device)
    first_failure = torch.full((env.num_envs,), float("nan"), device=env.device)

    for step in range(steps):
        if env.exit:
            raise RuntimeError("evaluation stopped before the trial was complete")
        env.commands.zero_()
        env.commands[:, 0] = speed
        runner.set_actions(
            runner.actor_cfg["actions"],
            runner.get_inference_actions(),
            runner.actor_cfg["disable_actions"],
        )
        env.step()

        # ORCAgym uses full force magnitude / body weight, clipped BEFORE averaging.
        forces = env.contact_forces[:, feet].norm(dim=-1)
        if not torch.isfinite(forces).all():
            raise RuntimeError("nonfinite foot forces during evaluation")
        normalized_load = (forces / body_weight[:, None]).clamp(0.0, 1.0)
        if not torch.isfinite(normalized_load).all():
            raise RuntimeError("nonfinite foot forces during evaluation")
        if not torch.isfinite(env.base_lin_vel[:, 0]).all():
            raise RuntimeError("nonfinite forward velocity during evaluation")
        total_load += normalized_load
        total_speed += env.base_lin_vel[:, 0]

        # Keep the full 10 seconds; do not silently join episodes after a fall.
        new_failure = (env.terminated | env.timed_out) & torch.isnan(first_failure)
        first_failure[new_failure] = (step + 1) * env.dt

    return {
        "mean_loads": (total_load / steps).cpu().numpy(),
        "body_weight_n": body_weight.cpu().numpy(),
        "first_failure_s": first_failure.cpu().numpy(),
        "mean_forward_speed_m_s": (total_speed / steps).cpu().numpy(),
        "num_samples": steps,
        "sample_dt_s": env.dt,
    }


def plot_foot_loads(mean_loads, output_path, duration=10.0):
    """Draw the four colored violins from per-trial averages, not raw samples."""
    import matplotlib

    matplotlib.use("Agg")  # Save a figure without opening a desktop window.
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    means = np.asarray(mean_loads)
    if means.ndim != 2 or means.shape[1] != 4 or means.shape[0] < 2:
        raise ValueError("mean_loads must have shape [at least 2 trials, 4 feet]")
    if not np.isfinite(means).all() or (means < 0).any() or (means > 1).any():
        raise ValueError("mean_loads must contain finite values between 0 and 1")

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    violins = ax.violinplot(
        means,
        positions=[-0.27, -0.09, 0.09, 0.27],
        widths=0.15,
        showmeans=False,
        showmedians=False,
        showextrema=True,
    )
    for violin, color in zip(violins["bodies"], FOOT_COLORS):
        violin.set_facecolor(color)
        violin.set_edgecolor(color)
        violin.set_alpha(0.3)
    ax.legend(
        handles=[
            Patch(facecolor=color, alpha=0.3, label=label)
            for color, label in zip(FOOT_COLORS, FOOT_LABELS)
        ],
        loc="upper right",
    )
    ax.set_xticks([0], ["111"])
    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(-0.03, 0.4)
    ax.set_xlabel("ORC Configuration")
    ax.set_ylabel(r"Average $F_i^{\mathrm{GRF}}$")
    ax.set_title(rf"Average $F_i^{{\mathrm{{GRF}}}}$ Over {duration:g}s for ORC(111)")
    ax.text(
        0.02,
        0.02,
        f"Go2 | one policy | {len(means)} trials",
        transform=ax.transAxes,
        fontsize=9,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_data(output_path, data, metadata):
    """Keep the trial averages and settings so the figure can be reproduced."""
    columns = [
        "trial",
        *FOOT_LABELS,
        "body_weight_n",
        "first_failure_s",
        "mean_forward_speed_m_s",
    ]
    with output_path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for trial, loads in enumerate(data["mean_loads"]):
            failure = data["first_failure_s"][trial]
            writer.writerow(
                [
                    trial,
                    *loads,
                    data["body_weight_n"][trial],
                    "" if np.isnan(failure) else failure,
                    data["mean_forward_speed_m_s"][trial],
                ]
            )
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )


def main(argv=None):
    args = get_args(argv)
    env, runner, checkpoint = setup(args)
    try:
        print(f"Checkpoint: {checkpoint}")
        print(
            f"Collecting {args.num_envs} trials of {args.duration:g}s "
            f"at {args.speed:g} m/s"
        )
        data = collect_foot_loads(env, runner, args.duration, args.speed)
        metadata = {
            "checkpoint": str(checkpoint),
            "iteration": runner.it,
            "policy_count": 1,
            "trials": args.num_envs,
            "duration_s": args.duration,
            "command_m_s": [args.speed, 0.0, 0.0],
            "seed": int(env.cfg.seed),
            "backend": args.backend,
            "device": args.device,
            "original_cfg": args.original_cfg,
            "domain_randomization": args.domain_randomization,
            "control_frequency_hz": 1.0 / env.dt,
            "physics_frequency_hz": 1.0 / env.cfg.sim_dt,
            "samples_per_trial": data["num_samples"],
            "force_definition": "clip(norm(force_xyz) / robot_weight, 0, 1)",
            "sampling": "after each control step; final physics substep",
            "averaging": "entire trial, including startup; no burn-in",
            "resets": "none within trials; failed trials included",
            "foot_order": list(FOOT_LABELS),
            "foot_names": list(FOOT_NAMES),
            "failed_trials": int(np.isfinite(data["first_failure_s"]).sum()),
            "kp": env.p_gains.cpu().tolist(),
            "kd": env.d_gains.cpu().tolist(),
            "paper": "https://arxiv.org/html/2402.08662v2#S4.SS1",
            "paper_reference": "10 trained policies x 50 trials; this uses one policy",
        }
    finally:
        env._backend.close()

    output = args.output or checkpoint.parent / "violin_plot.png"
    plot_foot_loads(data["mean_loads"], output, args.duration)
    save_data(output, data, metadata)
    print(
        f"Saved {output}, {output.with_suffix('.csv')}, {output.with_suffix('.json')}"
    )
    print(f"Trials with a termination: {metadata['failed_trials']}/{args.num_envs}")
    for foot, values in zip(FOOT_LABELS, data["mean_loads"].T):
        print(f"  {foot}: mean={values.mean():.4f}, std={values.std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
