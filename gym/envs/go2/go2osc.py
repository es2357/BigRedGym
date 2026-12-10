import math
import torch

from gym.envs.go2.go2 import Go2
from gym.utils.sampling import masked_update


class Go2Osc(Go2):
    """
    Go2Osc implemented based on the Emergent Gaits paper

    ORC(111) oscillator dynamics and phase rewards for Go2

        for mental sanity:
            paper leg naming convention vs code (from URDF):
            "RF" = "FR", "LF" = "FL", "RH" = "RR", "LH" = "RL"


        All per-leg tensors use (FL, FR, RL, RR)
    """

    # inherited order from LeggedRobot
    LEG_NAMES = ("FL", "FR", "RL", "RR")

    def _init_buffers(self):
        super()._init_buffers()

        self._gravity_magnitude = 9.81  # m/s^2

        # phi : each leg's phase angle [rad]
        self.oscillators = torch.zeros(self.num_envs, 4, device=self.device)
        # phi dot [rad/s]
        self.oscillators_vel = torch.zeros_like(self.oscillators)
        # [cos_FL, cos_FR, cos_RL, cos_RR, sin_FL, sin_FR, sin_RL, sin_RR]
        self.oscillator_obs = torch.zeros(self.num_envs, 8, device=self.device)
        self.grf = torch.zeros_like(self.oscillators)
        # nominal frequency [Hz]
        self.osc_omega = torch.full(
            (self.num_envs, 1),
            self.cfg.osc.omega_min,
            device=self.device,
            dtype=self.oscillators.dtype,
        )
        # sigma -- strength of force feedback
        self.osc_coupling = torch.full_like(self.osc_omega, self.cfg.osc.coupling_stop)
        # xi -- offset in feedback term
        self.osc_offset = torch.full_like(self.osc_omega, self.cfg.osc.offset)

        # self.osc_omega_target = self.cfg.osc.omega_min * torch.ones(
        #     self.num_envs, 1, device=self.device
        # )
        self.osc_omega_dir = torch.zeros(self.num_envs, 1, device=self.device)

        self.osc_enabled = torch.ones_like(self.oscillators, device=self.device, dtype=torch.bool)
        self.kp_obs = torch.ones(self.num_envs, 1, device=self.device) * self.cfg.control.stiffness["hip"]
        self.kd_obs = torch.ones(self.num_envs, 1, device=self.device) * self.cfg.control.damping["hip"]

        command_centers = torch.tensor(
            self.command_ranges["lin_vel_x"], device=self.device, dtype=torch.float
        )
        if command_centers.ndim != 1 or command_centers.numel() == 0:
            raise ValueError("Forward command centers must be a nonempty sequence")

        hip_names = [f"{leg}_hip_joint" for leg in self.LEG_NAMES]
        self._hip_indices = torch.tensor(
            self.robot_layout.dof_indices(hip_names),
            device=self.device,
            dtype=torch.long,
        )
        self._update_oscillator_observations()

    # _____________________ About the reset_mask: __________________
    # reset_mask : tells which simulated robots need episodes reset
    # [True, False, ... True] etc. : True resets all four oscillators of the robot
    # reset_mask shape: (num_envs) = number of robots training in parallel

    def _reset_idx(self, reset_mask):
        if not reset_mask.any():
            return
        super()._reset_idx(reset_mask)
        # The PD controller adds the nominal pose to these position offsets
        self.dof_pos_target.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.dof_pos_history.masked_fill_(reset_mask.unsqueeze(1), 0.0)

    def _reset_system(self, reset_mask):
        super()._reset_system(reset_mask)

        if self.cfg.control.randomize_gains:
            self.reset_gains_and_obs(reset_mask)

        self._reset_oscillators(reset_mask)

    def reset_gains_and_obs(self, reset_mask):
        # Randomize each environment's low-level controller gains
        # Update the observations for low-level controller gains
        candidate_p = (torch.rand(self.num_envs, 1, device=self.device) * (self.cfg.control.stiffness_range[1] - self.cfg.control.stiffness_range[0]) + self.cfg.control.stiffness_range[0]).expand(self.num_envs, self.p_gains.size()[1])
        masked_update(self.p_gains, candidate_p, reset_mask)
        candidate_d = (torch.rand(self.num_envs, 1, device=self.device) * (self.cfg.control.damping_range[1] - self.cfg.control.damping_range[0]) + self.cfg.control.damping_range[0]).expand(self.num_envs, self.d_gains.size()[1])
        masked_update(self.d_gains, candidate_d, reset_mask)
        # Update observations
        self.kp_obs[:,0] = self.p_gains[:,0]
        self.kd_obs[:,0] = self.d_gains[:,0]

    def _step_omega(self, dt):
        # Step the oscillator frequency, omega
        # 1st order system, like an RC circuit
        # This is meant to slow the rate at which omega can change, encouraging the policy to stick to an omega
        #self.osc_omega += dt * (1 / self.cfg.osc.omega_constant) * (torch.clamp(input=self.osc_omega_target, min=self.cfg.osc.omega_min, max=self.cfg.osc.omega_max) - self.osc_omega)

        # Actually, just give the model control of the rate of change directly
        self.osc_omega += dt * torch.clamp(input=self.osc_omega_dir, min=-1.0, max=1.0)
        self.osc_omega = torch.clamp(input=self.osc_omega, min=self.cfg.osc.omega_min, max=self.cfg.osc.omega_max)

    def _reset_oscillators(self, reset_mask):
        phases = torch.rand_like(self.oscillators) * (2 * math.pi)
        masked_update(self.oscillators, phases, reset_mask)
        # Reset contacts may be stale until the backend takes a physics step
        self.grf.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        # masked_update(self.oscillators_vel, self._compute_phase_velocity(), reset_mask)
        self._update_oscillator_parameters(reset_mask=reset_mask)
        self._update_oscillator_observations(reset_mask)
        masked_update(self.osc_omega_dir, torch.zeros_like(self.osc_omega_dir), reset_mask)


    def _compute_grf(self, grf_norm=True):
        """Return FL, FR, RL, RR force magnitudes, optionally divided by body weight"""
        forces = self.contact_forces[:, self.feet_indices, :]
        magnitudes = torch.linalg.vector_norm(forces, dim=-1)
        if not grf_norm:
            return magnitudes
        # each robot's weight
        # weight of Go2 with mass randomization applied to individual robots
        weight = self._backend.link_mass.sum(dim=1, keepdim=True)
        weight = weight * self._gravity_magnitude
        # F_GRF is between [0,1] in paper
        return (magnitudes / weight).clamp(0.0, 1.0)


    # omega = nominal oscillator frequency [Hz]
    # sigma = coupling -- strength of feedback from foot's GRF
    # xi = used to enable standing
    def _update_oscillator_parameters(self, reset_mask=None):
        """Set omega, sigma, and xi from commanded forward speed, Eq. (5)."""
        osc = self.cfg.osc
        abs_vx = self.commands[:, :1].abs() # magnitude of commanded forward velocity
        low_speed = abs_vx <= osc.stop_threshold

        ## Python FYI:
        #  torch.where(condition, value_if_true, value_if_false)
        #  clamp_max : allow up to max

        # omega = 1 at low speed; otherwise min(1.5 + |vx|, 4).
        # omega = torch.where(low_speed,
        #     osc.omega_stop,
        #     (osc.omega_base + abs_vx).clamp_max(osc.omega_max),
        # )

        # Force omega to be omega_stop when stopped
        # omega = torch.where(
        #     low_speed,
        #     osc.omega_stop,
        #     self.osc_omega.clamp(min=osc.omega_min, max=osc.omega_max),
        # )

        # omega = self.osc_omega
        # omega += torch.randn_like(self.osc_omega) * osc.omega_var

        # sigma = 4 at low speed; otherwise 1.
        # sigma = torch.where(low_speed,
        #     osc.coupling_stop,
        #     osc.coupling_move,
        # )
        # Optimize to remove torch.where
        sigma = osc.coupling_stop * low_speed + osc.coupling_move * ~low_speed
        sigma = sigma + torch.randn_like(sigma) * osc.coupling_var

        # omega = omega.clamp_min(osc.omega_min)
        # sigma = sigma.clamp_min(0.0)

        # xi = 1 at low speed; otherwise 0.
        # xi = torch.where(low_speed, osc.offset, 0.0)
        # We can optimize a little bit, since we're just setting this to 0
        xi = osc.offset * low_speed

        # Store parameters for all robots or only the selected robots
        for target, value in (
            # (self.osc_omega, omega),
            (self.osc_coupling, sigma),
            (self.osc_offset, xi),
        ):
            if reset_mask is None:
                target.copy_(value)
            else:
                masked_update(target, value, reset_mask)



    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        self._update_oscillator_parameters()

    def _post_physics_step(self):
        super()._post_physics_step()
        if self.cfg.osc.nullification_enabled:
            self._nullify_oscillators()
        self._step_omega(self.dt / self.cfg.control.decimation)
        self._step_oscillators(self.dt / self.cfg.control.decimation)

    def _nullify_oscillators(self):
        for e in range(self.osc_enabled.shape[0]):  # envs
            for o in range(4):
                if not self.osc_enabled[e, o].item():
                    self.oscillators[e, o] = 0
        self._update_oscillator_observations(reset_mask=None)


    def _compute_phase_velocity(self):
        """Compute phase velocity using Eq. (4)"""
        phi = self.oscillators
        omega = self.osc_omega
        sigma = self.osc_coupling
        F_grf = self.grf
        xi = self.osc_offset

        phi_dot = 2 * math.pi * (omega - sigma * F_grf * (torch.cos(phi) + xi))
        return phi_dot


    def _step_oscillators(self, dt=None):
        """Advance oscillator phases using Eq. (4)."""
        if dt is None:
            dt = self.dt / self.cfg.control.decimation

        self.grf = self._compute_grf()
        self.oscillators_vel = self._compute_phase_velocity()

        self.oscillators = (
            self.oscillators + self.oscillators_vel * dt
        ) % (2 * math.pi)

        self._update_oscillator_observations()

    def _update_oscillator_observations(self, reset_mask=None):
        """ convert four phase angles into observations for the policy:
        [cos_FL, cos_FR, cos_RL, cos_RR, sin_FL, sin_FR, sin_RL, sin_RR]"""
        phi = self.oscillators
        observations = torch.cat((phi.cos(), phi.sin()), dim=1)

        if reset_mask is None:
            self.oscillator_obs = observations
        else:
            masked_update(self.oscillator_obs, observations, reset_mask)

    def _resample_commands(self, command_mask):
        """ Choose new movement commands for selected robots
            Each command : [vx, vy, yaw_rate]
        """
        if not command_mask.any():
            return

        ranges = self.command_ranges
        new_commands = torch.empty_like(self.commands)

        # Forward velocity:
        # choose a center + add Gaussian noise (based on MIT cheetah)
        centers = self.commands.new_tensor(ranges["lin_vel_x"])
        choice = torch.randint(len(centers), (self.num_envs,), device=self.device)
        noise = torch.randn_like(new_commands[:, 0]) * self.cfg.commands.var
        new_commands[:, 0] = centers[choice] + noise

        # Lateral velocity and yaw rate.
        new_commands[:, 1].uniform_(-ranges["lin_vel_y"], ranges["lin_vel_y"])
        new_commands[:, 2].uniform_(-ranges["yaw_vel"], ranges["yaw_vel"])

        # Apply sampled commands only to selected robots.
        masked_update(self.commands, new_commands,command_mask)
        # MIT Cheetah command cases
        if 0 in self.cfg.commands.ranges.lin_vel_x:
            # 20% chance: keep only the forward command.
            drop = command_mask.unsqueeze(1) & (
                torch.rand(self.num_envs, 1, device=self.device) >= 0.8
            )
            self.commands[:, 1:].masked_fill_(drop, 0.0)

            # 20% chance: keep only the rotation command.
            drop = command_mask.unsqueeze(1) & (
                torch.rand(self.num_envs, 1, device=self.device) >= 0.8
            )
            self.commands[:, :2].masked_fill_(drop, 0.0)

            # 10% chance: set all commands to zero.
            drop = command_mask.unsqueeze(1) & (
                torch.rand(self.num_envs, 1, device=self.device) >= 0.9
            )
            self.commands.masked_fill_(drop, 0.0)

        # Update oscillator parameters using the final commands
        self._update_oscillator_parameters(command_mask)
        masked_update(
            self.oscillators_vel,
            self._compute_phase_velocity(),
            command_mask,
        )


    ## ______________________ REWARDS ________________________ ##

    """
    Inherited rewards from Go2:
        - linear command tracking
        - angular command tracking
        - orientation
        - min base height

    Inherited rewards from LeggedRobot:
        - squared torques
        - body-contact termination penalty

    """

    def _reward_swing_grf(self):
        """Penalize loading during positive-sine swing."""
        swing = torch.sin(self.oscillators).clamp_min(0.0)
        return -(self.grf * swing).sum(dim=1)

    def _reward_stance_grf(self):
        """Reward loading during negative-sine stance."""
        stance = (-torch.sin(self.oscillators)).clamp_min(0.0)
        return (self.grf * stance).sum(dim=1)

    def _reward_cursorial(self):
        """Penalize hip abduction/adduction away from zero."""
        hip_positions = self.get_state("dof_pos").index_select(1, self._hip_indices)
        return -hip_positions.square().mean(dim=1)

    def _reward_action_rate(self):
        """Match the reference first-difference penalty."""
        n = self.num_actuators
        change = (
            self.dof_pos_history[:, :n]
            - self.dof_pos_history[:, n:2 * n]
        )
        denominator = (self.dt * self.cfg.control.decimation) ** 2
        return -change.square().sum(dim=1) / denominator

    def _reward_action_rate2(self):
        """Match the reference second-difference penalty."""
        n = self.num_actuators
        change = (
            self.dof_pos_history[:, :n]
            - 2 * self.dof_pos_history[:, n:2 * n]
            + self.dof_pos_history[:, 2 * n:]
        )
        denominator = (self.dt * self.cfg.control.decimation) ** 2
        return -change.square().sum(dim=1) / denominator

    def _reward_small_omega(self):
        # Reward encourages omega near 0, or at least away from the maximum value
        sigma = ((self.cfg.osc.omega_max - self.cfg.osc.omega_min) / 2)**2 / (-math.log(0.5))
        # This sigma puts reward=0.5 at halfway between the max and min values
        return self._sqrdexp(self.osc_omega, sigma=sigma).sum(dim=1)
