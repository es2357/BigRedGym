"""Evaluate the effect of changing P and D gains (stiffness and damping) on a policy
"""

import argparse
import random
import sys
import time
import math

import torch
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb, ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches

from gym.utils.helpers import set_seed
from gym.utils.task_registry import task_registry


GAIT_OFFSETS = {
    # "Lat Seq Walk": (0.5,0.75,0.25),
    # "Amble": (0.5,0.8,0.3),
    "Trot": (0.5,0.5,0.0),
    "Pace":	(0.5,0.0,0.5),
    "Bound": (0.0,0.5,0.5),
    "Pronk": (0.0,0.0,0.0),
    # "Canter": (0.7,0.3,0.0),
    # "Trans Gallop": (0.9,0.5,0.4),
    # "Rot Gallop": (0.1,0.6,0.5)
}  # Trot, Pace, Bound, and Pronk are the real points of interest
# Other gaits from https://doi.org/10.48550/arXiv.2411.04787

GAIT_ORDER = list(GAIT_OFFSETS.keys())

GAIT_SIMILARITY_THRESHOLD = 0.3  # max distance from any gait; estimated based on the results of gait_distances_test.py
GAIT_CONCENTRATION_THRESHOLD = 0.5  # min avg of variation for leg offsets to be a consistent gait; 0 = inconsistent, 1 = consistent
MIN_GAIT_CYCLES = 5  # minimum number of gait cycles needed to be successful

focus_points = [(20,0.5),(25,4.5),(45,2.3),(40,4.0)]


def get_measure_args(argv=None):
    parser = argparse.ArgumentParser(description="Measure a Go2 policy's response to changing stiffness and damping")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--min_kp", type=float, default=0.0)
    parser.add_argument("--max_kp", type=float, default=50.0)
    parser.add_argument("--min_kd", type=float, default=0.0)
    parser.add_argument("--max_kd", type=float, default=5.0)
    parser.add_argument("--num_kp", type=int, default=25)
    parser.add_argument("--num_kd", type=int, default=50)
    parser.add_argument("--speed", type=float, default=1.5)
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Checkpoint root under logs/ (default: task config value)",
    )
    parser.add_argument(
        "--load_run",
        type=str,
        default=None,
        help="Run directory name under logs/<experiment_name>/ (default: latest)",
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=-1,
        help="Model iteration index (default: latest)",
    )
    parser.add_argument(
        "--original_cfg",
        action="store_true",
        help="Load environment and runner configs saved with the selected run.",
    )
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument(
        "--backend",
        type=str,
        default="mujoco",
        choices=["mujoco", "vsim"],
        help="Physics backend (vsim is CUDA-only; start via "
        "`uv run --env-file .env.vsim ...`)",
    )
    return parser.parse_args(argv)


def setup(args):
    # Register tasks (imports the task classes).
    import gym.envs  # noqa: F401

    env_cfg, train_cfg = task_registry.get_cfgs(
        args.task,
        original_cfg=args.original_cfg,
        experiment_name=args.experiment_name,
        load_run=args.load_run,
    )

    # Play-time overrides — small batch, long episodes, no pushes.
    env_cfg.env.num_envs = args.num_envs
    env_cfg.env.episode_length_s = 3  # changed from 50
    if hasattr(env_cfg, "commands"):
        env_cfg.commands.resampling_time = 9999
    if hasattr(env_cfg, "push_robots"):
        env_cfg.push_robots.toggle = False
    env_cfg.init_state.reset_mode = "reset_to_basic"
    if hasattr(env_cfg, "viewer"):
        env_cfg.viewer.show_ui = args.viewer_ui

    if args.seed is not None:
        env_cfg.seed = args.seed
        train_cfg.seed = args.seed
    else:
        env_cfg.seed = random.randint(0, 10000)
        train_cfg.seed = env_cfg.seed

    train_cfg.runner.device = args.device
    train_cfg.runner.resume = True
    if args.experiment_name is not None:
        train_cfg.runner.experiment_name = args.experiment_name
    if args.load_run is not None:
        train_cfg.runner.load_run = args.load_run
    train_cfg.runner.checkpoint = args.checkpoint
    train_cfg.logging.enable_local_saving = False

    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)
    set_seed(env_cfg.seed)

    env = task_registry.make_env(
        args.task,
        env_cfg,
        device=args.device,
        headless=args.headless,
        backend=args.backend,
    )

    runner = task_registry.make_alg_runner(env, train_cfg)
    runner.switch_to_eval()

    add_gait_tracking(env)

    return env, runner


def add_gait_tracking(env):
    # Add some things to the env to track foot contact history
    env.cfg.contact_on_force = 0.5
    env.cfg.contact_off_force = 0.1

    # Set a minimum touch time to prevent infinity from showing up
    env.cfg.min_touch_time = 0.05  # seconds

    # Create a bunch of buffers for the gait cycle calculations
    # I assume that creating and reusing buffers is better than making and destroying them every timestep
    env.old_foot_contacting = torch.zeros(env.num_envs, 4, device=env.device, dtype=torch.bool)  # last timestep contacts
    env.new_foot_contacting = torch.zeros(env.num_envs, 4, device=env.device, dtype=torch.bool)  # this timestep contacts
    env.recent_foot_contacts = torch.zeros(env.num_envs, 4, device=env.device, dtype=torch.bool)  # whether new and old are different
    env.last_foot_contact_times = torch.zeros(env.num_envs, 4, device=env.device)  # timesteps of the last start of contact from the previous timestep
    env.foot_contact_times = torch.zeros(env.num_envs, 4, device=env.device)  # timesteps of last start of contact

    # Leg index lookup
    env.leg_lookup = {}
    for l in range(len(env.LEG_NAMES)):
        env.leg_lookup[env.LEG_NAMES[l]] = l

    env.gait_cycles = [[] for i in range(env.num_envs)]  # variable-length list with gait cycle phase offsets as 3-tuples
    env.gait_durations = [[] for i in range(env.num_envs)]


def update_foot_contacts(env, t):
    # Update the tracked foot contact times
    # The gait cycle resets when the front right foot contacts the ground

    # Detect whether the feet are contacting
    # new_foot_contacting should be the same as old_foot_contacting by default
    # If the foot GRF is greater than the contact on force, set it to true
    env.new_foot_contacting = env.new_foot_contacting | (env.grf > env.cfg.contact_on_force)
    # If the foot GRF is less than the contact off force, set it to false
    env.new_foot_contacting = env.new_foot_contacting & ~(env.grf < env.cfg.contact_off_force)
    # For GRF values between contact_on_force and contact_off_force, keep whatever it was last time
    # This is accomplished by new_foot_contacting being originally the same as old_foot_contacting

    # Compare to old contacts to see whether the feet just touched down
    # This should be specifically whether it was false and now is true
    env.recent_foot_contacts = env.new_foot_contacting & ~env.old_foot_contacting

    # Remove touches that haven't lasted for more than the minimum touch time
    env.recent_foot_contacts[(t - env.foot_contact_times) < env.cfg.min_touch_time] = False

    # Update foot contact times with the current time
    env.last_foot_contact_times.copy_(env.foot_contact_times)
    env.foot_contact_times[env.recent_foot_contacts] = t

    # If the front right foot touched down, calculate the phase differences and report the cycle
    for e in range(env.num_envs):
        # Check if this env is still upright
        up = torch.sum(env.gravity_vec * env.projected_gravity, axis=1)[e].item()
        if up > 0:  # more upright than sideways is upright
            if env.recent_foot_contacts[e,env.leg_lookup["FR"]]:
                cycle_duration = t - env.last_foot_contact_times[e,env.leg_lookup["FR"]]
                gait_offsets = (
                    (env.foot_contact_times[e,env.leg_lookup["FL"]] - env.last_foot_contact_times[e,env.leg_lookup["FR"]]) / cycle_duration,
                    (env.foot_contact_times[e,env.leg_lookup["RR"]] - env.last_foot_contact_times[e,env.leg_lookup["FR"]]) / cycle_duration,
                    (env.foot_contact_times[e,env.leg_lookup["RL"]] - env.last_foot_contact_times[e,env.leg_lookup["FR"]]) / cycle_duration
                )
                if gait_offsets[0] < 0 or gait_offsets[1] < 0 or gait_offsets[2] < 0:
                    continue
                env.gait_cycles[e].append(gait_offsets)
                env.gait_durations[e].append(cycle_duration)
                # print(f"Gait completed! ({cycle_duration:.2f} seconds), ({env.gait_cycles[e][-1][0]:.2f},{env.gait_cycles[e][-1][1]:.2f},{env.gait_cycles[e][-1][2]:.2f})")
    # Update old contacts with new contacts
    env.old_foot_contacting.copy_(env.new_foot_contacting)


def reset_gains(env):
    # Reset the stiffness and damping (p_gains and d_gains) manually
    for actuator_index, name in enumerate(env.actuated_dof_names):
        matching_gains = [
            gain_name
            for gain_name in env.cfg.control.stiffness
            if gain_name in name
        ]
        if len(matching_gains) != 1:
            raise ValueError(
                f"expected exactly one PD gain match for {name!r}, "
                f"got {matching_gains}"
            )
        gain_name = matching_gains[0]
        env.p_gains[:, actuator_index] = env.cfg.control.stiffness[gain_name]
        env.d_gains[:, actuator_index] = env.cfg.control.damping[gain_name]


def play(env, runner):
    n_steps = int(env.max_episode_length)
    # Capture the starting positions of the envs
    start_root_states = env.root_states[:,:2].clone()
    sum_tracking_reward = torch.zeros_like(env.root_states[:,0])
    for step in range(n_steps):
        runner.set_actions(
            runner.actor_cfg["actions"],
            runner.get_inference_actions(),
            runner.actor_cfg["disable_actions"],
        )
        env.step()
        update_foot_contacts(env, env.max_episode_length_s * step / n_steps)
        sum_tracking_reward += env._reward_tracking_lin_vel()
        if env.exit:
            break
    # Record the distance traveled and whether the robot is upright
    # Need to offset for initial position (not always 0,0,0)
    displacement = torch.sum(env.commands[:,:2] * (env.root_states[:,:2] - start_root_states), axis=1)  # num envs x 2 --> root planar position 2-vectors
    upright = torch.sum(env.gravity_vec * env.projected_gravity, axis=1)  # 1 if upright, 0 if sideways, -1 if flipped


    # Create a buffer for the final average gait for each env
    final_gait = torch.zeros(env.num_envs, 3)  # FL/FR, RR/FR, RL/FR
    num_gait_cycles = torch.zeros(env.num_envs)
    final_gait_duration = torch.zeros(env.num_envs)
    final_gait_concentration = torch.zeros(env.num_envs, 3)

    # Calculate some stats about the gait cycles
    # Calculate the average gait from the last few cycles for each env
    # Unfortunately, I don't think this can be vectorized, but it only happens once per gain combo
    # The circular mean method of calculating angle means actually also nets you the variance for free
    # https://en.wikipedia.org/wiki/Circular_mean
    max_num_cycles = 5
    for e in range(env.num_envs):
        num_gait_cycles[e] = len(env.gait_cycles[e])
        if len(env.gait_cycles[e]) == 0:
            # Already zeros
            continue
        num_cycles = min(len(env.gait_cycles[e]), max_num_cycles)
        for l in range(len(env.LEG_NAMES)-1):
            sin_mean = sum([math.sin(2 * math.pi * env.gait_cycles[e][-i][l]) for i in range(1,num_cycles+1)]) / num_cycles
            cos_mean = sum([math.cos(2 * math.pi * env.gait_cycles[e][-i][l]) for i in range(1,num_cycles+1)]) / num_cycles
            final_gait[e,l] = (math.atan2(sin_mean, cos_mean) % (2 * math.pi)) / (2 * math.pi)
            final_gait_duration[e] = sum(env.gait_durations[e][-i] for i in range(1,num_cycles+1)) / num_cycles
            final_gait_concentration[e,l] = math.hypot(sin_mean, cos_mean)  # 1 = all the same, 0 = uniformly distributed

    return displacement, upright, sum_tracking_reward, final_gait, num_gait_cycles, torch.sum(final_gait_concentration,dim=1)/3, final_gait_duration


def format_seconds_to_hms(secs):
    minutes, seconds = divmod(int(secs), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}"


def gait_distance(gait_1, gait_2):
    # Distance (angle-corrected) for two gaits, represented by 3-tuple gait offsets
    # Vectorized; works with num_envs-by-3 tensors
    if gait_1.size()[1] != gait_2.size()[1]:
        print("Gait tensor sizes not the same!")
        return 0
    min_angles = torch.minimum(gait_1, gait_2)
    max_angles = torch.maximum(gait_1, gait_2)
    delta = max_angles - min_angles
    diff = torch.minimum(torch.abs(1.0 - delta), delta)
    return torch.sqrt(torch.sum(torch.pow(diff, 2), dim=1))


if __name__ == "__main__":
    print("Setup...")
    script_args = get_measure_args()

    stiffness = torch.linspace(script_args.min_kp, script_args.max_kp, script_args.num_kp)
    k_size = stiffness.size()[0]
    damping = torch.linspace(script_args.min_kd, script_args.max_kd, script_args.num_kd)
    d_size = damping.size()[0]

    class args:
        task = script_args.task
        device = script_args.device
        num_envs = script_args.num_envs
        seed = script_args.seed
        experiment_name = script_args.experiment_name
        load_run = script_args.load_run
        checkpoint = script_args.checkpoint
        original_cfg = script_args.original_cfg
        headless = True
        backend = script_args.backend
        viewer_ui = False
        keyboard = False

    print("Beginning sweep...")
    # Namespace(task='go2trot', device='cpu', num_envs=1, seed=None, experiment_name=None, load_run=None, checkpoint=-1, original_cfg=False, headless=False, backend='mujoco', viewer_ui=False, keyboard=True)
    # Simple metrics
    displacement_means = torch.zeros((k_size, d_size))
    displacement_stds = torch.zeros((k_size, d_size))
    upright_means = torch.zeros((k_size, d_size))
    upright_stds = torch.zeros((k_size, d_size))
    sum_forward_reward_means = torch.zeros((k_size, d_size))
    sum_forward_reward_stds = torch.zeros((k_size, d_size))

    # Gait-related stuff
    final_gait_means = torch.zeros((k_size, d_size, 3))
    final_gait_distances = torch.zeros((args.num_envs, len(GAIT_ORDER)))
    final_gait_categories = torch.ones((args.num_envs, 1)) * -1
    final_gait_distribution = torch.zeros((k_size, d_size, len(GAIT_ORDER)+2))
    # final_gait_distribution has slots for each prototypical gait and two more for transition gait and failed gait

    final_gait_duration_means = torch.zeros((k_size, d_size))
    final_gait_duration_stds = torch.zeros((k_size, d_size))

    with torch.no_grad():
        env, runner = setup(args)
        # Save the original stiffness and damping values to plot
        # This assumes that stiffness and damping is uniform across all joints
        orig_stiffness = list(env.cfg.control.stiffness.values())[0]
        orig_damping = list(env.cfg.control.damping.values())[0]
        # Starting the start time way before the sweep causes a big offset error
        # So we will start it immediately before
        start_time = time.time()
        for p_idx in range(stiffness.size()[0]):
            for d_idx in range(damping.size()[0]):
                now_time = time.time()
                percent_complete = (p_idx * damping.size()[0] + d_idx) / (stiffness.size()[0] * damping.size()[0])
                if percent_complete != 0:
                    print(f"Percent: {100 * percent_complete :.1f}% (Testing k={stiffness[p_idx]}, b={damping[d_idx]}); Elapsed: {format_seconds_to_hms(now_time - start_time)}; Estimated time remaining: {format_seconds_to_hms((now_time - start_time) / percent_complete - (now_time - start_time))} (Estimated total {format_seconds_to_hms((now_time - start_time) / percent_complete)})")
                env.reset()
                # Start with forward command
                env.commands[:] = 0.0
                env.commands[:, 0] = script_args.speed
                # Reset the stiffness and damping
                # Referencing the keys of the dicts allows this to work for any robot
                for key in env.cfg.control.stiffness.keys():
                    env.cfg.control.stiffness[key] = stiffness[p_idx]
                    env.cfg.control.damping[key] = damping[d_idx]
                reset_gains(env)
                add_gait_tracking(env)  # this also serves to reset gait tracking

                displacement, upright, sum_forward_reward, final_gait, num_gait_cycles, final_gait_concentration, final_gait_duration = play(env, runner)

                displacement_means[p_idx, d_idx] = torch.mean(displacement)
                displacement_stds[p_idx, d_idx] = torch.std(displacement)
                upright_means[p_idx, d_idx] = torch.mean(upright)
                upright_stds[p_idx, d_idx] = torch.std(upright)
                sum_forward_reward_means[p_idx, d_idx] = torch.mean(sum_forward_reward)
                sum_forward_reward_stds[p_idx, d_idx] = torch.std(sum_forward_reward)

                # Look through defined gaits to find distances
                for g in range(len(GAIT_ORDER)):
                    # Make a tensor of the prototypical/category gait
                    this_gait = torch.zeros_like(final_gait)
                    for i in range(3):
                        this_gait[:, i] = GAIT_OFFSETS[GAIT_ORDER[g]][i]
                    # Compute this column of the distance matrix
                    final_gait_distances[:,g] = gait_distance(final_gait, this_gait)
                min_values, min_indices = torch.min(final_gait_distances, dim=1)
                final_gait_categories = min_indices  # which category/prototypical gait each env falls into
                # Set observed gaits that are too far from any prototypical gaits to be in transition
                final_gait_categories[min_values > GAIT_SIMILARITY_THRESHOLD] = len(GAIT_ORDER)
                # Set observed gaits whose concentration is low enough to be in transition
                final_gait_categories[final_gait_concentration < GAIT_CONCENTRATION_THRESHOLD] = len(GAIT_ORDER)
                # Set observed gaits that didn't have enough cycles to be failed
                final_gait_categories[num_gait_cycles < MIN_GAIT_CYCLES] = len(GAIT_ORDER)+1
                # Update the final gait distribution with the different categories
                for g in range(len(GAIT_ORDER)+2):
                    final_gait_distribution[p_idx, d_idx, g] = torch.sum(final_gait_categories == g)

                final_gait_means[p_idx, d_idx, :] = torch.remainder(torch.atan2(torch.sum(torch.sin(final_gait),dim=0), torch.sum(torch.cos(final_gait),dim=0)), 2 * math.pi)
                final_gait_duration_means[p_idx, d_idx] = torch.mean(final_gait_duration)
                final_gait_duration_stds[p_idx, d_idx] = torch.std(final_gait_duration)

    class DatasetPackage:
        def __init__(self, data, title, cmap_label, cmap_cmap, filename):
            self.data = data
            self.title = title
            self.cmap_label = cmap_label
            self.cmap_cmap = cmap_cmap
            self.filename = filename

    # Package up the data and some descriptions
    datasets = [
        DatasetPackage(displacement_means, "Displacement products means", "Bigger positive = displacement matches commands", "viridis", "displacement_mean.png"),
        DatasetPackage(displacement_stds, "Displacement product stds", "Bigger value = more variation", "viridis", "displacement_std.png"),
        DatasetPackage(upright_means, "Upright products means", "1 = upright, 0 = sideways, -1 = upside-down", "magma", "upright_mean.png"),
        DatasetPackage(upright_stds, "Upright products stds", "Bigger value = more variation", "magma", "upright_std.png"),
        DatasetPackage(sum_forward_reward_means, "Sum of forward rewards means", "Bigger positive = forward velocity tracked better", "cividis", "sum_forward_reward_mean.png"),
        DatasetPackage(sum_forward_reward_stds, "Sum of forward rewards stds", "Bigger value = more variation", "cividis", "sum_forward_reward_std.png"),
        DatasetPackage(final_gait_duration_means, "Final gait cycle duration means", "Time (s)", "Greys", "final_gait_duration_mean.png"),
        DatasetPackage(final_gait_duration_stds, "Final gait cycle duration stds", "Time (s)", "Greys", "final_gait_duration_std.png")
    ]

    conditions_str = f"Envs: {script_args.num_envs}; Sim / Control Freq Ratio: {env.cfg.control.desired_sim_frequency / env.cfg.control.ctrl_frequency:.2g}; Speed: {script_args.speed:.2g} m/s"

    # Display the arrays as an image
    for dataset in datasets:
        plt.clf()
        plt.imshow(torch.flip(dataset.data, [0]), cmap=dataset.cmap_cmap, interpolation='nearest', aspect='auto',
                   extent =[torch.min(damping).item(), torch.max(damping).item(), torch.min(stiffness).item(),
                            torch.max(stiffness).item()])
        cbar = plt.colorbar()
        cbar.set_label(dataset.cmap_label, rotation=270, labelpad=15)
        plt.plot(orig_damping, orig_stiffness, 'o', markerfacecolor='none', markeredgecolor='red', label="Trained")
        plt.xlabel("Damping (derivative gain)")
        plt.ylabel("Stiffness (proportional gain)")
        plt.title(f"{dataset.title}\n" + conditions_str)
        plt.legend(loc='lower right')
        # plt.show()
        plt.savefig(dataset.filename)

    # Manually set up the gait diagrams
    augmented_gait_order = GAIT_ORDER + ["Transition", "Failed"]
    # Create an image based on the distribution info
    # Assign colors to each gait (with no gait = pure white)
    print(final_gait_distribution)
    gait_colors = [tuple(hsv_to_rgb((float(i) / len(GAIT_ORDER), 1, 0.75))) for i in range(len(GAIT_ORDER))]
    gait_colors += [(0.9,0.9,0.9), (0.1,0.1,0.1)]

    # Create a colormap and labels to use with plots
    gait_cmap = ListedColormap(gait_colors)
    gait_cmap_norm = BoundaryNorm(torch.arange(start=-0.5, end=len(augmented_gait_order)+0.5, step=1.0), gait_cmap.N+1)
    # We need the number to be the number of colors + 1 because of the fence-post problem

    gait_distribution_img = torch.zeros((k_size, d_size, 3))
    # Add color for the prototypical gaits, transition, and failure
    for g in range(len(GAIT_ORDER)+2):
        for i in range(3):
            gait_distribution_img[:,:,i] += gait_colors[g][i] * final_gait_distribution[:,:,g] / env.num_envs

    # Generate some individual-point distribution plots
    # Add the original trained Kp,Kd if it isn't already in the list of focus_points
    already_in = False
    for p in focus_points:
        if p[0] == orig_stiffness and p[1] == orig_damping:
            already_in = True
    if not already_in:
        focus_points = [(orig_stiffness, orig_damping)] + focus_points
    focus_points_idxs = [(torch.argmin(torch.abs(stiffness - p[0])), torch.argmin(torch.abs(damping - p[1]))) for p in focus_points]
    print("Nearest focus points: ", [(stiffness[p[0]], damping[p[1]]) for p in focus_points_idxs])
    focus_points_strings = [f"({p[0]:.2g},{p[1]:.2g})" for p in focus_points]
    plt.clf()
    points_gait_values = torch.zeros(len(focus_points))
    bottom = torch.zeros(len(focus_points))

    for g in range(len(augmented_gait_order)):
        # Get the focus point category values
        for p in range(len(focus_points)):
            pt_idxs = focus_points_idxs[p]
            points_gait_values[p] = final_gait_distribution[pt_idxs[0], pt_idxs[1], g] / env.num_envs
        plt.bar(focus_points_strings, points_gait_values, 0.5, label=augmented_gait_order[g], bottom=bottom, color=gait_colors[g])
        bottom += points_gait_values

    sm = plt.cm.ScalarMappable(cmap=gait_cmap, norm=gait_cmap_norm)
    cbar = plt.colorbar(sm, ax=plt.gca())  # label=""
    cbar.ax.set_yticks(range(len(augmented_gait_order)))
    cbar.ax.set_yticklabels(augmented_gait_order)

    plt.xlabel("Stiffness, Damping Gains")
    plt.ylabel("Proportion of trials")
    plt.title(
        f"Gait Distributions for some Gain Combos\n" + conditions_str)
    # plt.legend(loc="lower left")
    plt.savefig("points_gait_distributions.png")

    # Gait distribution plot
    plt.clf()
    plt.imshow(torch.flip(gait_distribution_img, [0]), interpolation='nearest', aspect='auto',
               extent=[torch.min(damping).item(), torch.max(damping).item(), torch.min(stiffness).item(),
                       torch.max(stiffness).item()])
    mark = plt.plot(orig_damping, orig_stiffness, 'o', markerfacecolor='none', markeredgecolor='red', label="Trained")
    focus_points = plt.plot([p[1] for p in focus_points], [p[0] for p in focus_points], 'x', markerfacecolor='none', markeredgecolor='limegreen', label="POI")

    sm = plt.cm.ScalarMappable(cmap=gait_cmap, norm=gait_cmap_norm)
    cbar = plt.colorbar(sm, ax=plt.gca())  # label=""
    cbar.ax.set_yticks(range(len(augmented_gait_order)))
    cbar.ax.set_yticklabels(augmented_gait_order)

    plt.xlabel("Damping (derivative gain)")
    plt.ylabel("Stiffness (proportional gain)")
    plt.title(
        f"Distribution of Final Gait\n" + conditions_str)
    handles = [mark[0], focus_points[0]]
    # for g in range(len(augmented_gait_order)):
    #     handles.append(mpatches.Patch(color=gait_colors[g], label=augmented_gait_order[g]))
    plt.legend(handles=handles, loc='lower right')
    # plt.show()
    plt.savefig("final_gait_distribution.png")