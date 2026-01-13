from __future__ import annotations

from typing import Tuple
from jaxtyping import PRNGKeyArray
import jax
import jax.numpy as jnp
import jax.random as jr
from flax.struct import dataclass

from cogni_drive.core.common import KinematicState2D
from cogni_drive.core.geometry import ModelCircle, Box
from cogni_drive.core.collision import Entity
from cogni_drive.core.kinematic_models import pointmass_kinematic_model
from cogni_drive.systems.environments.occluded_pedestrian.common import (
    PedestrianScriptState,
    EnvironmentState,
    PedestrianScript,
)
from cogni_drive.systems.environments.occluded_pedestrian.scripts.utils import (
    get_pedestrian_init_position,
    sample_from_range,
)


class ScriptPhase:
    """Defines the phases of the hesitation behavior state machine."""

    INACTIVE = 0
    HESITATE = 1
    MOVE = 2
    FINISHED = 3
    DECELERATING = 4
    STOPPING = 5


@dataclass
class HesitationState(PedestrianScriptState):
    """
    Dynamic state for the `HesitationScript`.

    Attributes:
        phase: The current phase of the state machine (e.g., INACTIVE, MOVE).
        phase_timer: A timer to track the duration of the current phase.
        sampled_max_acceleration: The maximum acceleration for the pedestrian
            sampled for this specific episode.
        sampled_max_velocity: The maximum velocity for the pedestrian
            sampled for this episode.
        sampled_target_velocity: The target velocity for the pedestrian
            sampled for the current move phase.
        current_move_duration: The duration for the current move phase,
            sampled dynamically.
        current_hesitation_duration: The duration for the current hesitation
            phase, sampled dynamically.
        sampled_trigger_distance: The longitudinal distance threshold to start
            the pedestrian's movement.
    """

    phase: int = ScriptPhase.INACTIVE
    phase_timer: float = 0.0
    sampled_target_velocity: float = 0.0
    current_move_duration: float = 0.0
    current_hesitation_duration: float = 0.0
    sampled_trigger_distance: float = 0.0


@dataclass
class HesitationScript(PedestrianScript):
    """
    Configuration for the Hesitation script.

    The pedestrian, after being triggered by the ego vehicle's distance,
    alternates between moving for a random duration and hesitating for a
    random duration until it reaches its target y-position.

    Attributes:
        trigger_distance_range: The range [min, max] of distance (in meters)
            at which the pedestrian can be triggered to start moving.
        hesitation_duration_range: The range [min, max] of durations (in
            seconds) for each hesitation phase.
        move_duration_range: The range [min, max] of durations (in seconds)
            for each moving phase.
        target_y_position: The y-coordinate the pedestrian aims to reach.
    """

    trigger_distance_range: Tuple[float, float] = (15.0, 40.0)
    hesitation_duration_range: Tuple[float, float] = (0.5, 2.0)
    move_duration_range: Tuple[float, float] = (0.5, 2.0)
    target_y_position: float = 4.0

    def reset_script_state(
        self,
        *,
        random_key: PRNGKeyArray,
        occluder_pos: Box,
    ) -> HesitationState:
        """
        Initializes the state for the `HesitationScript`.
        """
        keys = jr.split(random_key, 4)

        # Sample pedestrian properties for the episode
        sampled_accel = sample_from_range(keys[0], self.pedestrian_max_acceleration)
        sampled_max_vel = sample_from_range(keys[1], self.pedestrian_max_velocity)
        # CHANGED: Sample distance instead of TTC
        sampled_trigger_dist = sample_from_range(keys[2], self.trigger_distance_range)

        ped_pos = get_pedestrian_init_position(keys[3], self, occluder_pos)

        ped_kinematics = KinematicState2D(
            position=ped_pos, velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
        )
        ped_shape = ModelCircle(radius=self.pedestrian_safe_distance)
        pedestrian_entity = Entity(kinematics=ped_kinematics, model_shape=ped_shape)

        return HesitationState(
            pedestrian_entity=pedestrian_entity,
            initial_pedestrian_state=ped_kinematics,
            sampled_max_acceleration=sampled_accel,
            sampled_max_velocity=sampled_max_vel,
            sampled_target_velocity=0.0,  # Initialize with a dummy value
            sampled_trigger_distance=sampled_trigger_dist,
        )

    def execute_script_step(
        self,
        env_state: EnvironmentState,
        *,
        random_key: PRNGKeyArray,
        dt: float,
    ) -> HesitationState:
        """
        Executes one step of the dynamic hesitation logic.
        """
        script_state: HesitationState = env_state.script_state
        ego_kinematics: KinematicState2D = env_state.ego_entity.kinematics
        ped_kinematics: KinematicState2D = script_state.pedestrian_entity.kinematics

        # Split random key for potential sampling in this step
        move_key, hesitate_key, inactive_key, vel_key = jr.split(random_key, 4)

        # --- Phase Transition Logic ---
        distance_to_ped = (
            script_state.pedestrian_entity.kinematics.position[0]
            - ego_kinematics.position[0]
        )

        distance_positive = distance_to_ped > 0

        # Check if car has passed pedestrian longitudinally
        car_has_passed = ~distance_positive

        # Trigger logic (CHANGED: Distance based)
        is_initially_triggered = (
            (distance_to_ped < script_state.sampled_trigger_distance)
            & (script_state.phase == ScriptPhase.INACTIVE)
            & distance_positive
        )

        # --- Position and Goal Checks ---
        y_pos = script_state.pedestrian_entity.kinematics.position[1]
        has_reached_target = y_pos >= self.target_y_position

        # --- State Machine Transitions ---
        def handle_inactive(state: HesitationState):
            """
            Transition to MOVE once the ego is close enough (Distance triggered).
            The first move duration is sampled here.
            """

            def start_moving():
                initial_move_duration = sample_from_range(
                    inactive_key, self.move_duration_range
                )
                new_vel_unclamped = sample_from_range(
                    vel_key, self.pedestrian_init_velocity
                )
                new_vel = jnp.minimum(new_vel_unclamped, state.sampled_max_velocity)
                return state.replace(
                    phase=ScriptPhase.MOVE,
                    phase_timer=0.0,
                    current_move_duration=initial_move_duration,
                    sampled_target_velocity=new_vel,
                )

            # If car has passed, finish immediately.
            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: jax.lax.cond(
                    is_initially_triggered,
                    start_moving,
                    lambda: state,
                ),
            )

        def handle_hesitate(state: HesitationState):
            """
            After hesitating, always transition back to MOVE.
            A new move duration is sampled for the next phase.
            """
            next_phase_timer = state.phase_timer + dt
            is_timer_expired = next_phase_timer >= state.current_hesitation_duration

            # Use separate keys for duration and direction
            move_duration_key, direction_key = jr.split(move_key)
            new_move_duration = sample_from_range(
                move_duration_key, self.move_duration_range
            )

            # Sample a new target velocity.
            # To increase difficulty, we allow a small chance of negative velocity (moving backwards slightly).
            # We sample from [-0.5 * max_vel, max_vel] to bias towards moving forward but allow oscillation.
            # But here we reuse sample_from_range which is uniform [min, max].
            # Instead of changing utility, we can just do a simple logic:
            # We'll stick to positive init velocity range for the base magnitude,
            # but maybe flip the sign occasionally or just allow the range to be negative in config?
            # Let's do a hardcoded modification here to introduce "back-and-forth" behavior:

            raw_vel_mag = sample_from_range(vel_key, self.pedestrian_init_velocity)

            # Use random check to decide direction.
            should_move_back = (
                jr.uniform(direction_key) < 0.3
            )  # 30% chance to move back

            # If moving back, we reduce speed to simulate "hesitant stepping back"
            direction_sign = jnp.where(should_move_back, -0.5, 1.0)

            new_vel = (
                jnp.minimum(raw_vel_mag, state.sampled_max_velocity) * direction_sign
            )

            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(
                    phase=ScriptPhase.STOPPING
                ),  # Car passed -> Emergency stop
                lambda: jax.lax.cond(
                    is_timer_expired,
                    lambda: state.replace(
                        phase=ScriptPhase.MOVE,
                        phase_timer=0.0,
                        current_move_duration=new_move_duration,
                        sampled_target_velocity=new_vel,
                    ),
                    lambda: state.replace(phase_timer=next_phase_timer),
                ),
            )

        def handle_decelerating(state: HesitationState):
            """
            Wait until the pedestrian comes to a full stop before starting the hesitation timer.
            """
            is_stopped = (
                jnp.abs(script_state.pedestrian_entity.kinematics.velocity[1]) <= 1e-3
            )

            new_hesitation_duration = sample_from_range(
                hesitate_key, self.hesitation_duration_range
            )

            return jax.lax.cond(
                is_stopped,
                lambda: jax.lax.cond(
                    car_has_passed,
                    lambda: state.replace(phase=ScriptPhase.FINISHED),
                    lambda: state.replace(
                        phase=ScriptPhase.HESITATE,
                        phase_timer=0.0,
                        current_hesitation_duration=new_hesitation_duration,
                    ),
                ),
                lambda: jax.lax.cond(
                    car_has_passed,
                    lambda: state.replace(phase=ScriptPhase.STOPPING),
                    lambda: state,  # Stay in DECELERATING until stopped
                ),
            )

        def handle_move(state: HesitationState):
            """
            The core logic: first check if the target has been reached. If so,
            finish. Otherwise, after a move phase, always transition to DECELERATING.
            """

            def finish_script():
                """Target is reached, terminate the script."""
                return state.replace(phase=ScriptPhase.FINISHED)

            def stop_moving():
                """
                If the target is not yet reached, transition to DECELERATING
                to bring the pedestrian to a stop.
                """
                next_phase_timer = state.phase_timer + dt
                is_timer_expired = next_phase_timer >= state.current_move_duration

                return jax.lax.cond(
                    is_timer_expired,
                    lambda: state.replace(phase=ScriptPhase.DECELERATING),
                    lambda: state.replace(phase_timer=next_phase_timer),
                )

            # Main decision tree:
            # 1. Car passed -> STOPPING
            # 2. Target reached -> Finish
            # 3. Otherwise -> Continue logic
            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(phase=ScriptPhase.STOPPING),
                lambda: jax.lax.cond(has_reached_target, finish_script, stop_moving),
            )

        def handle_stopping(state: HesitationState):
            is_stopped = (
                jnp.abs(script_state.pedestrian_entity.kinematics.velocity[1]) <= 1e-3
            )
            return jax.lax.cond(
                is_stopped,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: state,
            )

        def handle_finished(state: HesitationState):
            """Stay in the FINISHED phase."""
            return state

        # --- Main Dispatch ---
        next_script_state = jax.lax.switch(
            script_state.phase,
            [
                handle_inactive,
                handle_hesitate,
                handle_move,
                handle_finished,
                handle_decelerating,
                handle_stopping,
            ],
            script_state,
        )

        # --- Kinematics Update Logic ---
        def move_logic(
            current_state: HesitationState, current_kinematics: KinematicState2D
        ):
            """Applies acceleration to reach the target velocity (Bang-Bang)."""
            delta_v = (
                current_state.sampled_target_velocity - current_kinematics.velocity[1]
            )
            req_accel = delta_v / dt
            ay = jnp.clip(
                req_accel,
                -current_state.sampled_max_acceleration,
                current_state.sampled_max_acceleration,
            )
            accel = jnp.array([0.0, ay])
            return pointmass_kinematic_model(current_kinematics, accel, dt)

        def stop_logic(
            current_state: HesitationState, current_kinematics: KinematicState2D
        ):
            """
            Brings the pedestrian to a stop by applying maximum deceleration.
            """
            current_velocity_y = current_kinematics.velocity[1]

            # Apply maximum deceleration against the direction of velocity.
            # If velocity is zero, no deceleration needed.
            sign_v = jnp.sign(current_velocity_y)
            is_moving = jnp.abs(current_velocity_y) > 0

            deceleration = -sign_v * current_state.sampled_max_acceleration

            # Use where to avoid -0.0 * accel if velocity is 0
            ay = jnp.where(is_moving, deceleration, 0.0)

            # Calculate tentative next velocity
            next_velocity_y_tentative = current_velocity_y + ay * dt

            # Check if sign flips (velocity crosses zero)
            sign_next = jnp.sign(next_velocity_y_tentative)
            will_cross_zero = (sign_v != sign_next) & is_moving

            # If crossing zero, we stop exactly at zero.
            final_velocity = jnp.where(will_cross_zero, 0.0, next_velocity_y_tentative)

            # If crossing zero, the effective acceleration for this step is just enough to stop.
            # We don't need to recalculate ay for pointmass model because we force velocity in output.
            # But to be precise with pointmass model:
            # v_next = v_curr + a * dt => a = (v_next - v_curr) / dt
            effective_ay = (final_velocity - current_velocity_y) / dt

            accel = jnp.array([0.0, effective_ay])

            return pointmass_kinematic_model(current_kinematics, accel, dt)

        def stay_put_logic(
            current_state: HesitationState, current_kinematics: KinematicState2D
        ):
            return current_kinematics.replace(
                velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
            )

        def stopping_logic(
            current_state: HesitationState, current_kinematics: KinematicState2D
        ):
            """
            Applies maximum braking to bring the pedestrian to a stop as quickly as possible.
            Used when the vehicle has passed but the pedestrian is still moving.
            """
            current_velocity_y = current_kinematics.velocity[1]

            # Assume moving forward. If already stopped or negative, just stop.
            # Max braking deceleration
            # Note: Velocity can be negative in hesitation script (backward move).
            # So we decel against velocity direction.
            sign_v = jnp.sign(current_velocity_y)
            is_moving = jnp.abs(current_velocity_y) > 0

            req_accel = -sign_v * current_state.sampled_max_acceleration

            # Check if we will stop (cross zero) in this step
            next_velocity = current_velocity_y + req_accel * dt

            will_stop = (jnp.sign(next_velocity) != sign_v) | (next_velocity == 0.0)

            def stop_now():
                return current_kinematics.replace(
                    velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
                )

            def brake():
                accel = jnp.array([0.0, req_accel])
                return pointmass_kinematic_model(current_kinematics, accel, dt)

            return jax.lax.cond(will_stop & is_moving, stop_now, brake)

        # Determine kinematics for the *new* phase.
        unclamped_next_kinematics = jax.lax.switch(
            next_script_state.phase,
            [
                stay_put_logic,  # INACTIVE
                stay_put_logic,  # HESITATE (Explicitly stay put)
                move_logic,  # MOVE
                stay_put_logic,  # FINISHED
                stop_logic,  # DECELERATING
                stopping_logic,  # STOPPING
            ],
            next_script_state,
            ped_kinematics,
        )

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
