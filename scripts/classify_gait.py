"""Run a trained policy and classify robot 0 from its measured foot contacts."""

import math

import torch

from gym.utils.gait_classifier import LEG_NAMES, GaitClassifier, GaitResult

# Support both direct script execution and importing this file as a module.
if __package__:
    from .play import get_play_parser, setup, setup_viewer
else:
    from play import get_play_parser, setup, setup_viewer


# The classifier expects FR first, followed by FL, RR, RL.
FOOT_NAMES = tuple(f"{leg}_foot" for leg in LEG_NAMES)


def get_args(argv=None):
    # Keep the usual playback options, then add contact-detection settings.
    parser = get_play_parser()
    parser.description = "Play a Go2 policy and classify robot 0's footfalls"
    parser.set_defaults(num_envs=1)
    parser.add_argument("--duration", type=float, default=30, help="Simulation seconds")
    parser.add_argument(
        "--contact_on", type=float, default=5, help="Touchdown cutoff (N; tune to Go2)"
    )
    parser.add_argument(
        "--contact_off", type=float, default=2, help="Liftoff cutoff (N; tune to Go2)"
    )
    args = parser.parse_args(argv)
    if not 0 < args.duration < math.inf or args.num_envs < 1:
        parser.error("duration must be finite and positive; num_envs must be positive")
    if not 0 <= args.contact_off < args.contact_on < math.inf:
        parser.error("contact cutoffs must satisfy 0 <= off < on < infinity")
    return args


def format_result(result):
    """Use the same readable result in the terminal and viewer."""
    lines = [f"Gait: {result.label}"]
    if result.valid:
        lines.append(
            f"Nearest: {result.nearest_gait} | distance: {result.distance:.2f}"
        )
        phases = ", ".join(f"{phase:.2f}" for phase in result.relative_phases)
        phase_legs = ", ".join(LEG_NAMES[1:])
        lines.append(f"RPD ({phase_legs} relative to {LEG_NAMES[0]}) [rad]: {phases}")
    elif result.reason:
        lines.append(result.reason)
    return "\n".join(lines)


# Playback uses trained weights; there is no learning or gradient calculation.
@torch.no_grad()
def classify(env, runner, args):
    """Sample robot 0 at control frequency; clear history after each reset."""
    # Look up feet by name because each simulator can store bodies differently.
    foot_indices = torch.tensor(
        env.robot_layout.body_indices(FOOT_NAMES), device=env.device, dtype=torch.long
    )
    classifier = GaitClassifier(
        contact_on=args.contact_on, contact_off=args.contact_off
    )
    start_step = env.common_step_counter
    previous_episode_step = int(env.episode_length_buf[0])
    viewer = getattr(env._backend, "_viewer", None)

    print(
        f"Robot 0 | sampling {1 / env.dt:g} Hz | "
        f"contact cutoffs: on={args.contact_on:g} N, off={args.contact_off:g} N "
        "(starting values; tune from contact traces)",
        flush=True,
    )
    # Read raw force magnitudes in newtons; oscillator GRF values are normalized.
    forces = env.contact_forces[0, foot_indices].norm(dim=-1).cpu().numpy()
    result = classifier.update(0.0, forces)
    last_text = None
    last_cycle_time = None
    while not env.exit:
        time_s = (env.common_step_counter - start_step) * env.dt
        text = format_result(result)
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
        if episode_ended:
            result = GaitResult("Resetting", reason="Episode ended")
        else:
            time_s = (env.common_step_counter - start_step) * env.dt
            forces = env.contact_forces[0, foot_indices].norm(dim=-1).cpu().numpy()
            result = classifier.update(time_s, forces)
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
