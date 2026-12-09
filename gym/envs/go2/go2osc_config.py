"""ORC(111) configuration adapted to Go2 and BigRedGym's PPO2 runner"""

from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg


BASE_KP = 20#(50+20)/2
BASE_KD = 2.5#(4.5+0.5)/2

TRAINING = True

class Go2OscCfg(Go2Cfg):
    TRAINING = TRAINING

    class env(Go2Cfg.env):
        num_envs = 4096
        episode_length_s = 10.0

    class init_state(Go2Cfg.init_state):
        # Begin from the nominal Go2 pose at rest.
        reset_mode = "reset_to_basic"
        lin_vel = [0.0, 0.0, 0.0]
        ang_vel = [0.0, 0.0, 0.0]

    class control(Go2Cfg.control):
        stiffness = {"hip": BASE_KP, "thigh": BASE_KP, "calf": BASE_KP}
        damping = {"hip": BASE_KD, "thigh": BASE_KD, "calf": BASE_KD}
        stiffness_range = [20, 40]
        damping_range = [0.5, 3.5]
        randomize_gains = TRAINING
        ctrl_frequency = 50
        desired_sim_frequency = 500

    class osc:
        # Eq. (5): low-speed
        stop_threshold = 0.5
        omega_stop = 0.0  # 1.0
        if TRAINING:
            coupling_stop = 4.0  # sigma
        else:
            coupling_stop = 4.0  # sigma
        offset = 1.0       # xi

        # Eq. (5): moving
        omega_base = 1.5
        omega_min = 0.0  # 0.1
        omega_max = 4.0
        if TRAINING:
            coupling_move = 1.0  # sigma; xi is zero
        else:
            coupling_move = 1.0  # sigma; xi is zero

        # Follow the deterministic dynamics printed in Eq. (4).
        process_noise_std = 0.0
        # Reference standard deviations; set all three to zero for diagnostics.
        omega_var = 0.1  # 0.25
        coupling_var = 0.25

        # Control parameters
        omega_constant = 2.5  # 1st-order control time constant


    class commands(Go2Cfg.commands):
        resampling_time = 3.0
        var = 0.1

        class ranges(Go2Cfg.commands.ranges):
            lin_vel_x = [0.0, 0.25, 0.45, 0.5,
            0.55, 0.75, 1.0, 1.25]
            lin_vel_y = 1.0
            yaw_vel = 3.0

    class push_robots(Go2Cfg.push_robots):
        toggle = True
        interval_s = 5.0
        max_push_vel_xy = 0.3

    class domain_randomization(Go2Cfg.domain_randomization):
        class startup(Go2Cfg.domain_randomization.startup):
            contact_friction_range = [0.5, 1.0]
            link_mass_scale_range = [0.9, 1.1]

        class episode(Go2Cfg.domain_randomization.episode):
            scale_ranges = {}  # Keep the nominal PD gains fixed.

    class scaling(Go2Cfg.scaling):
        base_ang_vel = [0.3, 0.3, 0.1]
        # Canonical joint order: FL, FR, RL, RR; hip, thigh, calf per leg.
        dof_pos = 4 * [0.2, 0.3, 0.3]
        dof_pos_obs = dof_pos
        dof_pos_target = dof_pos
        kp_obs = 35
        kd_obs = 3.5
        osc_omega = 5.0
        osc_omega_target = 5.0


class Go2OscRunnerCfg(Go2RunnerCfg):
    class actor(Go2RunnerCfg.actor):
        frequency = 50
        hidden_dims = [256, 256, 128]
        activation = "elu"
        normalize_obs = False
        obs = [
            "base_ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos_obs",
            "dof_vel",
            "oscillator_obs",
            "dof_pos_target",
            "osc_omega",
            "osc_omega_dir",
            "kp_obs",
            "kd_obs",
        ]
        smooth_exploration = False
        actions = ["dof_pos_target", "osc_omega_dir"]
        add_noise = False
        disable_actions = False

        class noise:
            # The runner applies these directly; phase features stay exact.
            base_ang_vel = 0.01
            dof_pos_obs = 0.01
            dof_vel = 0.005

    class critic(Go2RunnerCfg.critic):
        hidden_dims = [128, 64]
        activation = "elu"
        normalize_obs = False
        obs = [
            "base_height",
            "base_lin_vel",
            "base_ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos_obs",
            "dof_vel",
            "oscillator_obs",
            "oscillators_vel",
            "dof_pos_target",
            "osc_omega_dir",
            "osc_omega",
            "kp_obs",
            "kd_obs"
        ]

        class reward(Go2RunnerCfg.critic.reward):
            class weights(Go2RunnerCfg.critic.reward.weights):
                tracking_lin_vel = 4.0  # 4.0
                tracking_ang_vel = 4.0
                lin_vel_z = 0.0
                ang_vel_xy = 0.0
                orientation = 1.0
                torques = 12 * 5.0e-7  # Local torque reward uses a joint mean.
                # Keep Go2 smoothing: its formulas differ from ORCAgym's.
                action_rate = 0.1
                action_rate2 = 0.05
                swing_grf = 5.0
                stance_grf = 5.0
                cursorial = 0.15
                small_omega = 0.15  # 0.5 is too high

            class termination_weight(Go2RunnerCfg.critic.reward.termination_weight):
                termination = 0.15

    class algorithm(Go2RunnerCfg.algorithm):
        # # Reference collection size; four passes of eight minibatches per update.
        # rollout_size = 4096 * 32
        # batch_size = rollout_size // 8
        # max_gradient_steps = 4 * 8
        # clip_param = 0.2
        # entropy_coef = 0.02
        # learning_rate = 1.0e-5
        # schedule = "adaptive"
        # desired_kl = 0.01
        # lr_range = [1.0e-5, 3.0e-4]
        # lr_ratio = 1.5
        # use_clipped_value_loss = True
        # max_grad_norm = 1.0
        # discount_horizon = 1.0
        # GAE_bootstrap_horizon = 2.0

        # both
        gamma = 0.99  # ?
        lam = 0.95  # ?
        # shared
        batch_size = 2 ** 15  # works out to be twice of the original
        max_gradient_steps = 24  # same as original
        # new
        clip_param = 0.2  # same
        learning_rate = 1.0e-3  # originally 1.0e-3 (100x original), now original (to help with nan issue)
        max_grad_norm = 1.0  # same
        rollout_size = 2 ** 16  # this works out to be half of the original
        # Critic
        use_clipped_value_loss = True  # same
        # Actor
        entropy_coef = 0.02  # originally 1/20 of original, now equal
        schedule = "adaptive"  # could be adaptive, fixed
        desired_kl = 0.01  # same
        lr_range = [2e-5, 1e-2]  # much wider range
        lr_ratio = 1.5  # same

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2_osc_freq_control"
        run_name = "go2_osc_freq_control"
        max_iterations = 2000
        save_interval = 25
        algorithm_class_name = "PPO2"
        resume = False
