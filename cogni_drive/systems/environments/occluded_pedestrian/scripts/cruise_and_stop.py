from __future__ import annotations

from typing import Tuple
from jaxtyping import PRNGKeyArray
import jax
import jax.numpy as jnp
import jax.random as jr
from flax.struct import dataclass

from cogni_drive.core.common import KinematicState2D
from cogni_drive.core.geometry import Box, ModelCircle
from cogni_drive.core.collision import Entity
from cogni_drive.core.kinematic_models import pointmass_kinematic_model
from cogni_drive.systems.environments.occluded_pedestrian.common import (
    EnvironmentState,
    PedestrianScriptState,
    PedestrianScript,
)
from cogni_drive.systems.environments.occluded_pedestrian.scripts.utils import (
    get_pedestrian_init_position,
    sample_from_range,
)


class ScriptPhase:
    """Defines the phases of the cruise and stop behavior state machine."""

    INACTIVE = 0
    ACCELERATING = 1
    CRUISING = 2
    DECELERATING = 3
    FINISHED = 4
    STOPPING = 5


@dataclass
class CruiseAndStopState(PedestrianScriptState):
    """
    Dynamic state for the `CruiseAndStopScript`.

    Attributes:
        phase: The current phase of the state machine (e.g., INACTIVE, CRUISING).
        sampled_max_acceleration: The maximum acceleration for the pedestrian
            sampled for this specific episode.
        sampled_max_velocity: The maximum velocity for the pedestrian
            sampled for this episode.
        sampled_cruise_velocity: The target cruise velocity for the pedestrian
            sampled for this specific episode.
        sampled_target_y_position: The target y-position for the pedestrian
            to stop at, sampled for this specific episode.
        sampled_trigger_distance: The distance threshold for triggering
            the pedestrian's movement, sampled for this episode.
    """

    phase: int = ScriptPhase.INACTIVE
    sampled_cruise_velocity: float = 0.0
    sampled_target_y_position: float = 0.0
    sampled_trigger_distance: float = 0.0


@dataclass
class CruiseAndStopScript(PedestrianScript):
    """
    Configuration for the Cruise and Stop script using Bang-Bang control and distance triggering.

    The pedestrian waits until the longitudinal distance to the ego vehicle drops
    below a sampled threshold. Then, it accelerates with maximum capability (Bang-Bang)
    to a cruising speed, maintains it, and performs a precision stop at a target position.

    Attributes:
        trigger_distance_range: Range to sample the trigger distance in meters.
        target_y_position_range: Range to sample the final target y-position.
        acceleration_noise_std: Standard deviation of the Gaussian noise added
            to acceleration during the cruising phase.
        cruising_p_gain: The proportional gain for the speed controller during
            the cruising phase. Lower values allow for more velocity drift (noise),
            while higher values enforce the target speed more strictly.
    """

    trigger_distance_range: Tuple[float, float]
    target_y_position_range: Tuple[float, float]
    acceleration_noise_std: float = 1.0
    cruising_p_gain: float = 5.0

    def reset_script_state(
        self,
        *,
        random_key: PRNGKeyArray,
        occluder_pos: Box,
    ) -> CruiseAndStopState:
        """
        Initializes the state for the `CruiseAndStopScript`.

        Args:
            random_key: PRNG key for sampling random parameters.
            occluder_pos: The bounding box of the occluder object.

        Returns:
            The initialized script state.
        """
        keys = jr.split(random_key, 5)

        # Sample dynamic properties for the episode
        sampled_accel = sample_from_range(keys[0], self.pedestrian_max_acceleration)
        sampled_init_vel = sample_from_range(keys[1], self.pedestrian_init_velocity)
        sampled_max_vel = sample_from_range(keys[2], self.pedestrian_max_velocity)
        sampled_trigger_dist = sample_from_range(keys[3], self.trigger_distance_range)
        sampled_target_y = sample_from_range(keys[4], self.target_y_position_range)

        ped_pos = get_pedestrian_init_position(keys[4], self, occluder_pos)

        ped_kinematics = KinematicState2D(
            position=ped_pos, velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
        )
        ped_shape = ModelCircle(radius=self.pedestrian_safe_distance)
        pedestrian_entity = Entity(kinematics=ped_kinematics, model_shape=ped_shape)

        return CruiseAndStopState(
            pedestrian_entity=pedestrian_entity,
            initial_pedestrian_state=ped_kinematics,
            sampled_max_acceleration=sampled_accel,
            sampled_max_velocity=sampled_max_vel,
            sampled_cruise_velocity=jnp.minimum(sampled_init_vel, sampled_max_vel),
            sampled_target_y_position=sampled_target_y,
            sampled_trigger_distance=sampled_trigger_dist,
        )

    def execute_script_step(
        self,
        env_state: EnvironmentState,
        *,
        random_key: PRNGKeyArray,
        dt: float,
    ) -> CruiseAndStopState:
        """
        Executes one step of the cruise and stop logic.

        Args:
            env_state: The current global environment state.
            random_key: PRNG key for stochastic behavior (e.g. noise).
            dt: Time step duration.

        Returns:
            The updated script state.
        """

        script_state: CruiseAndStopState = env_state.script_state
        ego_kinematics: KinematicState2D = env_state.ego_entity.kinematics
        ped_kinematics: KinematicState2D = script_state.pedestrian_entity.kinematics

        noise_key = random_key

        # --- State Transition Conditions ---
        distance_to_ped = ped_kinematics.position[0] - ego_kinematics.position[0]
        distance_positive = distance_to_ped > 0
        car_has_passed = ~distance_positive

        # Trigger logic:
        # 1. Distance is within the sampled threshold.
        # 2. Script is currently INACTIVE.
        is_initially_triggered = (
            (distance_to_ped < script_state.sampled_trigger_distance)
            & (script_state.phase == ScriptPhase.INACTIVE)
            & distance_positive
        )

        is_cruise_speed_reached = (
            ped_kinematics.velocity[1] >= script_state.sampled_cruise_velocity
        )

        # Begin decelerating when remaining distance is less than stopping distance.
        # stopping_distance = v^2 / (2 * a)
        # We use a buffer of `v * dt * 1.2` to account for discrete time step delays.
        # A buffer < 1.0 * dt poses a high risk of overshooting because the agent might
        # miss the ideal braking point by up to one full time step.
        # 1.2 is a tight but safe margin to ensure `req_accel <= max_accel`.
        stopping_distance = (ped_kinematics.velocity[1] ** 2) / (
            2 * script_state.sampled_max_acceleration + 1e-6
        ) + ped_kinematics.velocity[1] * dt * 1.2
        distance_to_target = (
            script_state.sampled_target_y_position - ped_kinematics.position[1]
        )
        is_time_to_decelerate = distance_to_target <= stopping_distance

        is_stopped = ped_kinematics.velocity[1] <= 0

        # --- State Machine Handlers ---
        def handle_inactive(state: CruiseAndStopState):
            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: jax.lax.cond(
                    is_initially_triggered,
                    lambda: state.replace(phase=ScriptPhase.ACCELERATING),
                    lambda: state,
                ),
            )

        def handle_accelerating(state: CruiseAndStopState):
            # Critical Fix: Check for deceleration condition even during acceleration.
            # If the target is close, we might need to brake before ever reaching cruise speed.
            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(phase=ScriptPhase.STOPPING),
                lambda: jax.lax.cond(
                    is_time_to_decelerate,
                    lambda: state.replace(phase=ScriptPhase.DECELERATING),
                    lambda: jax.lax.cond(
                        is_cruise_speed_reached,
                        lambda: state.replace(phase=ScriptPhase.CRUISING),
                        lambda: state,
                    ),
                ),
            )

        def handle_cruising(state: CruiseAndStopState):
            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(phase=ScriptPhase.STOPPING),
                lambda: jax.lax.cond(
                    is_time_to_decelerate,
                    lambda: state.replace(phase=ScriptPhase.DECELERATING),
                    lambda: state,
                ),
            )

        def handle_decelerating(state: CruiseAndStopState):
            return jax.lax.cond(
                is_stopped,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: jax.lax.cond(
                    car_has_passed,
                    lambda: state.replace(phase=ScriptPhase.STOPPING),
                    lambda: state,
                ),
            )

        def handle_stopping(state: CruiseAndStopState):
            return jax.lax.cond(
                is_stopped,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: state,
            )

        def handle_finished(state: CruiseAndStopState):
            return state

        # --- Main Dispatch ---
        next_script_state = jax.lax.switch(
            script_state.phase,
            [
                handle_inactive,
                handle_accelerating,
                handle_cruising,
                handle_decelerating,
                handle_finished,
                handle_stopping,
            ],
            script_state,
        )

        # --- Kinematics Update Logic ---
        def update_kinematics(state: CruiseAndStopState, kinematics: KinematicState2D):
            def inactive_or_finished_logic():
                # Return kinematics that correspond to a full stop.
                return kinematics.replace(
                    velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
                )

            def accelerating_logic():
                """
                Applies Bang-Bang control: accelerate with maximum capability until
                target speed is reached.
                """
                # Calculate the acceleration required to reach the target speed exactly in this step.
                # If this is greater than max_accel, we clip it. This effectively behaves like
                # full throttle (Bang-Bang) but prevents significant overshooting in one step.
                delta_v = state.sampled_cruise_velocity - kinematics.velocity[1]
                req_accel = delta_v / dt

                ay = jnp.clip(
                    req_accel,
                    -state.sampled_max_acceleration,
                    state.sampled_max_acceleration,
                )
                accel = jnp.array([0.0, ay])
                return pointmass_kinematic_model(kinematics, accel, dt)

            def cruising_logic():
                # Revert to P-Controller for cruising to enhance uncertainty.
                # Using a "soft" gain instead of a "hard" correction (1/dt)
                # allows the noise to create persistent velocity drifts (random walk behavior).
                # This makes the pedestrian's future position harder to predict,
                # which is better for robustness testing.
                error = state.sampled_cruise_velocity - kinematics.velocity[1]
                noise = jr.normal(noise_key) * self.acceleration_noise_std

                ay = jnp.clip(
                    error * self.cruising_p_gain + noise,
                    -state.sampled_max_acceleration,
                    state.sampled_max_acceleration,
                )
                accel = jnp.array([0.0, ay])
                return pointmass_kinematic_model(kinematics, accel, dt)

            def decelerating_logic():
                """
                Brings the pedestrian to a stop smoothly and accurately using closed-loop control.

                Calculates the required deceleration to stop exactly at the target position:
                a_req = -v^2 / (2 * d_remain)
                """
                current_velocity_y = kinematics.velocity[1]
                distance_to_target = (
                    state.sampled_target_y_position - kinematics.position[1]
                )

                # Ensure distance is positive to avoid division by zero or wrong direction
                distance_to_target = jnp.maximum(distance_to_target, 1e-3)

                is_moving = current_velocity_y > 0

                # Closed-loop deceleration calculation
                required_deceleration = -(current_velocity_y**2) / (
                    2 * distance_to_target
                )

                # Clip deceleration to physical limits
                deceleration = jnp.clip(
                    required_deceleration, -state.sampled_max_acceleration, 0.0
                )

                # Time required to come to a full stop from current velocity with calculated deceleration.
                time_to_stop = -current_velocity_y / (deceleration - 1e-6)

                def perfect_stop():
                    # Stop: Just set velocity/acceleration to zero.
                    # No snap-to-target logic, allowing slight position error for physical continuity.
                    return kinematics.replace(
                        velocity=jnp.zeros(2),
                        acceleration=jnp.zeros(2),
                    )

                def continue_deceleration():
                    # Apply the calculated closed-loop deceleration.
                    ay = jnp.where(is_moving, deceleration, 0.0)
                    accel = jnp.array([0.0, ay])
                    return pointmass_kinematic_model(kinematics, accel, dt)

                # If moving and time to stop is less than a timestep, stop.
                # Otherwise, continue decelerating.
                should_stop = is_moving & (time_to_stop < dt)

                return jax.lax.cond(
                    should_stop,
                    perfect_stop,
                    continue_deceleration,
                )

            def stopping_logic():
                """
                Applies maximum braking to bring the pedestrian to a stop as quickly as possible.
                Used when the vehicle has passed but the pedestrian is still moving.
                """
                current_velocity_y = kinematics.velocity[1]

                # Assume moving forward. If already stopped or negative, just stop.
                # Max braking deceleration
                req_accel = -state.sampled_max_acceleration

                # Check if we will stop in this step: v_next = v + a*dt
                # If v + a*dt <= 0, we stop.
                next_velocity = current_velocity_y + req_accel * dt

                will_stop = next_velocity <= 0

                def stop_now():
                    return kinematics.replace(
                        velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
                    )

                def brake():
                    accel = jnp.array([0.0, req_accel])
                    return pointmass_kinematic_model(kinematics, accel, dt)

                return jax.lax.cond(will_stop, stop_now, brake)

            return jax.lax.switch(
                state.phase,
                [
                    inactive_or_finished_logic,
                    accelerating_logic,
                    cruising_logic,
                    decelerating_logic,
                    inactive_or_finished_logic,
                    stopping_logic,
                ],
            )

        unclamped_next_kinematics = update_kinematics(next_script_state, ped_kinematics)

        # Apply a final, global velocity clamp for robustness.
        clamped_vy = jnp.clip(
            unclamped_next_kinematics.velocity[1],
            -next_script_state.sampled_max_velocity,
            next_script_state.sampled_max_velocity,
        )
        next_kinematics = unclamped_next_kinematics.replace(
            velocity=jnp.array([unclamped_next_kinematics.velocity[0], clamped_vy])
        )

        return next_script_state.replace(
            pedestrian_entity=script_state.pedestrian_entity.replace(
                kinematics=next_kinematics
            )
        )
