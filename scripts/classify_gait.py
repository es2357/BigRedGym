"""Run a trained policy and classify robot 0 with the gain sweep's gait rules."""

import math
from pathlib import Path

import torch

from gym.utils.gait_classifier import (
    GAIT_SIMILARITY_THRESHOLD,
    MIN_GAIT_CYCLES,
    LEG_NAMES,
    GaitClassifier,
    GaitResult,
)
from gym.utils.original_cfg import load_original_cfgs_from_run

# Support both direct script execution and importing this file as a module.
if __package__:
    from .play import get_play_parser, setup, setup_viewer
else:
    from play import get_play_parser, setup, setup_viewer


# Raw foot forces in recordings use the same order as the classifier.
FOOT_NAMES = tuple(f"{leg}_foot" for leg in LEG_NAMES)


def get_args(argv=None):
    # Keep the usual playback options, then add contact-detection settings.
    parser = get_play_parser()
    parser.description = "Play a Go2 policy and classify robot 0's footfalls"
    parser.set_defaults(num_envs=1)
    parser.add_argument("--duration", type=float, default=30, help="Simulation seconds")
    parser.add_argument(
        "--contact_on",
        type=float,
        default=0.5,
        help="Contact on threshold as a fraction of body weight (sweep: 0.5)",
    )
    parser.add_argument(
        "--contact_off",
        type=float,
        default=0.1,
        help="Contact off threshold as a fraction of body weight (sweep: 0.1)",
    )
    args = parser.parse_args(argv)
    if not 0 < args.duration < math.inf or args.num_envs < 1:
        parser.error("duration must be finite and positive; num_envs must be positive")
    if not 0 <= args.contact_off < args.contact_on <= 1:
        parser.error("normalized contact cutoffs must satisfy 0 <= off < on <= 1")
    return args


def format_result(result):
    """Use the same readable result in the terminal and viewer."""
    lines = [f"Gait: {result.label}"]
    if result.valid:
        lines.append(
            f"Nearest: {result.nearest_gait} | "
            f"distance: {result.distance:.2f} / {GAIT_SIMILARITY_THRESHOLD:.2f}"
        )
        phases = ", ".join(f"{phase:.2f}" for phase in result.relative_phases)
        phase_legs = ", ".join(LEG_NAMES[1:])
        lines.append(
            f"RPD ({phase_legs} relative to {LEG_NAMES[0]}) [cycles]: {phases}"
        )
        lines.append(
            f"Cycles used: {result.cycles_used} | "
            f"concentration: {result.concentration:.2f}"
        )
    elif result.reason:
        lines.append(result.reason)
    return "\n".join(lines)


def get_gait_inputs(env):
    # The sweep reads env.grf, which is force magnitude divided by body weight.
    # Its leg order can differ from the FR, FL, RR, RL order used by this class.
    leg_lookup = {leg: i for i, leg in enumerate(env.LEG_NAMES)}
    foot_indices = [leg_lookup[leg] for leg in LEG_NAMES]
    grf = env.grf[0, foot_indices].detach().cpu()
    upright = (env.gravity_vec[0] * env.projected_gravity[0]).sum().item()
    return grf, upright


def _format_config_gains(gains):
    """Keep uniform gains short, but retain joint names for mixed settings."""
    if not gains:
        return "unavailable"
    values = {name: float(value) for name, value in gains.items()}
    if len(set(values.values())) == 1:
        return f"{next(iter(values.values())):g}"
    return ", ".join(f"{name}={value:g}" for name, value in values.items())


def _format_control_gains(control):
    return (
        f"Kp={_format_config_gains(control.stiffness)} | "
        f"Kd={_format_config_gains(control.damping)}"
    )


def get_training_gain_text(runner, task):
    """Read nominal training gains beside the checkpoint actually loaded."""
    checkpoint = getattr(runner, "loaded_checkpoint_path", None)
    if checkpoint is None or task is None:
        return "Trained (nominal): unavailable"
    try:
        training_cfg, _ = load_original_cfgs_from_run(task, Path(checkpoint).parent)
        gains = _format_control_gains(training_cfg.control)
    except Exception as error:
        # Optional annotations must not prevent playback of an older checkpoint.
        print(f"Training gains unavailable for {checkpoint}: {error}", flush=True)
        return "Trained (nominal): unavailable"
    return f"Trained (nominal): {gains}"


def _format_actual_gains(gains):
    values = gains.detach().cpu().reshape(-1)
    if values.numel() == 0:
        return "unavailable"
    low, high = values.min().item(), values.max().item()
    if low == high:
        return f"{low:g}"
    return f"{low:.3g}-{high:.3g} (joint range)"


def format_gain_info(env, training_text):
    """Separate saved nominal gains from configured and actual playback gains."""
    control = getattr(getattr(env, "cfg", None), "control", None)
    nominal = _format_control_gains(control) if control is not None else "unavailable"
    p_gains = getattr(env, "p_gains", None)
    d_gains = getattr(env, "d_gains", None)
    if p_gains is None or d_gains is None:
        actual = "unavailable"
    else:
        actual = (
            f"Kp={_format_actual_gains(p_gains[0])} | "
            f"Kd={_format_actual_gains(d_gains[0])}"
        )
    return "\n".join(
        (training_text, f"Run (nominal): {nominal}", f"Run (actual robot 0): {actual}")
    )


# Playback uses trained weights; there is no learning or gradient calculation.
@torch.no_grad()
def classify(env, runner, args):
    """Sample robot 0 at control frequency; clear history after each reset."""
    classifier = GaitClassifier(
        contact_on=args.contact_on, contact_off=args.contact_off
    )
    start_step = env.common_step_counter
    sample_step = 0
    previous_episode_step = int(env.episode_length_buf[0])
    viewer = getattr(env._backend, "_viewer", None)
    training_text = get_training_gain_text(runner, getattr(args, "task", None))

    print(
        f"Robot 0 | sampling {1 / env.dt:g} Hz | "
        f"normalized contact thresholds: on={args.contact_on:g}, "
        f"off={args.contact_off:g} | averaging {MIN_GAIT_CYCLES} cycles",
        flush=True,
    )
    # The sweep starts tracking after its first control step, with time t = 0.
    result = classifier.result
    last_text = None
    last_cycle_time = None
    while not env.exit:
        time_s = (env.common_step_counter - start_step) * env.dt
        text = format_gain_info(env, training_text) + "\n" + format_result(result)
        # Show each new gait cycle, but avoid repeating unchanged waiting messages.
        new_cycle = result.valid and result.time_s != last_cycle_time
        if text != last_text or new_cycle:
            line = text.replace("\n", " | ")
            print(f"[{time_s:6.2f}s] {line}", flush=True)
            if hasattr(viewer, "set_texts"):
                viewer.set_texts((None, None, text, ""))
            last_text = text
            last_cycle_time = result.time_s
        if time_s >= args.duration:
            break
        if viewer is not None and not viewer.is_running():
            break

        # Ask the trained policy for joint targets, then advance one control step.
        runner.set_actions(
            runner.actor_cfg["actions"],
            runner.get_inference_actions(),
            runner.actor_cfg["disable_actions"],
        )
        env.step()

        # A keyboard reset rewinds the counter. Never join cycles across a reset.
        current_episode_step = int(env.episode_length_buf[0])
        episode_ended = bool(env.terminated[0] | env.timed_out[0])
        if current_episode_step <= previous_episode_step or episode_ended:
            classifier.reset()
            sample_step = 0
        if episode_ended:
            result = GaitResult("Resetting", reason="Episode ended")
        else:
            grf, upright = get_gait_inputs(env)
            result = classifier.update(sample_step * env.dt, grf, upright=upright)
            sample_step += 1
        runner.reset_envs()
        previous_episode_step = int(env.episode_length_buf[0])
    return result


def main(argv=None):
    args = get_args(argv)
    env = None
    try:
        env, runner = setup(args)
        # Viewer setup clears commands; restore the commands chosen by the task.
        commands = env.commands.clone()
        setup_viewer(env, args)
        env.commands.copy_(commands)
        classify(env, runner, args)
    except KeyboardInterrupt:
        pass
    finally:
        # Release the simulator even if playback or closing the window fails.
        if env is not None:
            viewer = getattr(env._backend, "_viewer", None)
            try:
                if viewer is not None:
                    viewer.close()
            finally:
                env._backend.close()


if __name__ == "__main__":
    main()
