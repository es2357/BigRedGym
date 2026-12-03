"""Deploy the saved Go2 OSC multispeed model_2000.pt through custom hooks.

Select with GO2_CUSTOM_IMPLEMENTATION=pd_emergent.py before starting deployment.
The TA must supply GO2_FORCE_SENSOR_ORDER (comma-separated leg names) and
GO2_FORCE_NEWTONS_PER_UNIT (one value or four comma-separated values).
GO2_FORCE_ZERO_OFFSET optionally supplies offsets in the same sensor order.
Those calibration values can also be set on CustomDeployConfig below.

Oscillators and joint vectors use FL, FR, RL, RR order.
Scalar hardware force approximates the full 3D force norm used in simulation.
Training covered forward speeds from 0 to 1.25 m/s, with zero lateral/yaw
commands. Deployment conservatively restricts forward speed to 0--1.0 m/s.
Select this implementation for both PC export and the robot process. Supply
force calibration wherever the controller runs; SSH does not automatically
forward these environment variables to the robot.
"""

import math
import os

import torch


class CustomDeployConfig:
    task_name = "go2_osc"
    experiment_name = "go2_osc"
    ctrl_freq = 50
    kp = 30.0
    kd = 0.5
    default_dof_pos = torch.tensor([0.0, 0.66, -1.36] * 4)
    exp_moving_avg = False
    command_limits = {"lin_vel_x": 1.0, "lin_vel_y": 0.0, "yaw_vel": 0.0}
    load_run = "Dec03_02-39-18_gain_obs"
    checkpoint = 2000

    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "commands",
        "dof_pos_obs",
        "dof_vel",
        "oscillator_obs",
        "dof_pos_target",
        "kp_obs",
        "kd_obs"
    ]
    custom_obs_sizes = {"oscillator_obs": 8, "kp_obs": 1, "kd_obs": 1}

    class DeployScaling:
        base_ang_vel = 0.3#[0.3, 0.3, 0.1]
        projected_gravity = 1.0
        commands = [3.0, 1.0, 3.0]
        dof_pos_obs = [0.2, 0.3, 0.3] * 4
        dof_vel = [2.0, 2.0, 4.0] * 4
        oscillator_obs = 1.0
        # Also used to multiply the actor's raw output into radian offsets.
        dof_pos_target = [0.2, 0.3, 0.3] * 4
        kp_obs = 35
        kd_obs = 3.5

    # Set these from measured/confirmed hardware conventions, not assumed units.
    # Conversion and offsets may be scalar or one value per sensor channel.
    # Signed conversion supports sensors whose compression readings decrease.
    force_sensor_order = None
    force_newtons_per_unit = None
    force_zero_offset = 0.0

    # Nominal saved Go2 model: URDF inertial masses sum to 16.087 kg.
    # This denominator matches simulated robot weight, not per-leg weight.
    training_weight_newtons = 16.087 * 9.81

    # Match the deterministic oscillator dynamics used during training.
    omega_var = 0.0
    coupling_var = 0.0
    process_noise_std = 0.0
    # Hold the latest calibrated force sample over five 2 ms Euler steps.
    # This approximates, rather than reproduces, fresh 500 Hz simulator forces.
    oscillator_substeps = 5


def _force_calibration():
    """Resolve explicit calibration before the controller opens robot clients."""
    cfg = CustomDeployConfig
    expected_legs = ("FL", "FR", "RL", "RR")
    sensor_order = os.environ.get("GO2_FORCE_SENSOR_ORDER", cfg.force_sensor_order)
    if isinstance(sensor_order, str):
        sensor_order = tuple(leg.strip().upper() for leg in sensor_order.split(","))
    if (
        sensor_order is None
        or len(sensor_order) != 4
        or set(sensor_order) != set(expected_legs)
    ):
        raise ValueError(
            "The TA must set GO2_FORCE_SENSOR_ORDER to the four verified "
            "LowState foot_force leg names, e.g. FR,FL,RR,RL only if confirmed."
        )

    def sensor_values(environment_name, configured_value):
        value = os.environ.get(environment_name, configured_value)
        if value is None:
            raise ValueError(
                f"The TA must set {environment_name} from the hardware calibration."
            )
        if isinstance(value, str):
            value = [float(part.strip()) for part in value.split(",")]
        values = torch.as_tensor(value, dtype=torch.float32).flatten()
        if values.numel() == 1:
            values = values.expand(4)
        if values.shape != (4,) or not torch.isfinite(values).all():
            raise ValueError(
                f"{environment_name} must contain one or four finite values."
            )
        return values.clone()

    conversion = sensor_values("GO2_FORCE_NEWTONS_PER_UNIT", cfg.force_newtons_per_unit)
    if (conversion == 0).any():
        raise ValueError("GO2_FORCE_NEWTONS_PER_UNIT must be nonzero for every sensor.")
    offsets = sensor_values("GO2_FORCE_ZERO_OFFSET", cfg.force_zero_offset)
    weight = float(cfg.training_weight_newtons)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("training_weight_newtons must be positive and finite.")
    indices = torch.tensor(
        [sensor_order.index(leg) for leg in expected_legs], dtype=torch.long
    )
    return indices, conversion, offsets, weight


def get_custom_buffers_dict():
    """Initialize one robot's phases and validate the force conversion."""
    indices, conversion, zero_offset, weight = _force_calibration()
    phases = torch.rand(4) * (2 * math.pi)
    return {
        "oscillators": phases,
        "oscillators_vel": torch.full((4,), 2 * math.pi),
        "oscillator_obs": torch.cat((phases.cos(), phases.sin())),
        "grf": torch.zeros(4),
        "osc_omega": torch.tensor([1.0]),
        "osc_coupling": torch.tensor([4.0]),
        "osc_offset": torch.tensor([1.0]),
        "osc_force_indices": indices,
        "osc_force_zero_offset": zero_offset,
        "osc_force_conversion": conversion,
        "osc_training_weight": weight,
        "kp_obs": torch.tensor([30.0]),
        "kd_obs": torch.tensor([0.5])
    }


def update_custom_buffers(main_controller, t):
    """Advance one control interval, using the latest received foot forces.

    The template calls this before refreshing last_command. That command is
    therefore the one held over the preceding interval being integrated here.
    Five numerical substeps use the same latest force sample; this differs
    from the five fresh physics force samples available during training.
    """
    del t  # Integrate one nominal control interval, rather than wall-clock time.
    mc = main_controller
    with mc.last_lowstate_msg_lock:
        msg = mc.last_lowstate_msg
        if msg is None:
            return
        raw_force = torch.as_tensor(list(msg.foot_force), dtype=torch.float32)

    force_newtons = (
        (raw_force - mc.osc_force_zero_offset) * mc.osc_force_conversion
    ).clamp_min(0.0)
    ordered_force = force_newtons.index_select(0, mc.osc_force_indices)
    mc.grf.copy_((ordered_force / mc.osc_training_weight).clamp(0.0, 1.0))

    speed = float(_policy_commands(mc)[0])

    stopped = speed <= 0.5
    omega = 1.0 if stopped else min(4.0, 1.5 + speed)
    coupling = 4.0 if stopped else 1.0
    cfg = CustomDeployConfig
    mc.osc_omega.fill_(omega)
    mc.osc_coupling.fill_(coupling)
    if cfg.omega_var > 0:
        mc.osc_omega.add_(
            cfg.omega_var * torch.randn_like(mc.osc_omega)
        ).clamp_min_(0.1)
    if cfg.coupling_var > 0:
        mc.osc_coupling.add_(
            cfg.coupling_var * torch.randn_like(mc.osc_coupling)
        ).clamp_min_(0.0)
    mc.osc_offset.fill_(1.0 if stopped else 0.0)

    substep_dt = (1.0 / mc.cfg.ctrl_freq) / cfg.oscillator_substeps
    for _ in range(cfg.oscillator_substeps):
        feedback = mc.osc_coupling * mc.grf * (mc.oscillators.cos() + mc.osc_offset)
        velocity = 2 * math.pi * (mc.osc_omega - feedback)
        if cfg.process_noise_std > 0:
            velocity += (
                2 * math.pi * cfg.process_noise_std * torch.randn_like(velocity)
            )
        mc.oscillators_vel.copy_(velocity)
        mc.oscillators.add_(velocity * substep_dt).remainder_(2 * math.pi)

    mc.oscillator_obs.copy_(torch.cat((mc.oscillators.cos(), mc.oscillators.sin())))

    mc.kp_obs.copy_(torch.tensor([mc.cfg.kp * mc.kp_mult]))
    mc.kd_obs.copy_(torch.tensor([mc.cfg.kd * mc.kd_mult]))


def get_custom_obs_pieces():
    return {
        "commands": _get_obs_commands,
        "oscillator_obs": _get_obs_oscillator_obs,
        "kp_obs": _get_kp_obs,
        "kd_obs": _get_kd_obs
    }


def _policy_commands(main_controller):
    """Use the same forward-only command bounds for actor and force feedback."""
    with main_controller.last_command_lock:
        commands = main_controller.last_command.clone()
    commands[0].clamp_(0.0, CustomDeployConfig.command_limits["lin_vel_x"])
    commands[1:] = 0.0
    return commands


def _get_obs_commands(main_controller, lowstate_msg):
    return _policy_commands(main_controller)


def _get_obs_oscillator_obs(main_controller, lowstate_msg):
    # Raw values: cos(FL, FR, RL, RR), then sin(FL, FR, RL, RR).
    # The host applies DeployScaling when it assembles all 53 observations.
    return main_controller.oscillator_obs

def _get_kp_obs(main_controller, lowstate_msg):
    return main_controller.cfg.kp * main_controller.kp_mult

def _get_kd_obs(main_controller, lowstate_msg):
    return main_controller.cfg.kd * main_controller.kd_mult
