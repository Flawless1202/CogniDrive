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
    """Defines the phases of the hidden acceleration behavior state machine."""

    INACTIVE = 0
    SLOW_MOVE = 1
    SUDDEN_DASH = 2
    FINISHED = 3
    STOPPING = 4


@dataclass
class HiddenAccelerationState(PedestrianScriptState):
    """
    Dynamic state for the `HiddenAccelerationScript`.

    Attributes:
        phase: The current phase of the state machine.
        sampled_max_acceleration: The maximum acceleration for the pedestrian
            sampled for the dash phase of this episode.
        sampled_max_velocity: The maximum velocity for the pedestrian
            sampled for this episode.
        sampled_trigger_distance: The distance threshold to start the initial slow movement.
        sampled_slow_move_velocity: The target velocity for the slow move phase,
            sampled for this episode.
        sampled_slow_move_acceleration: The acceleration limit for the slow move
            phase, sampled for this episode.
        sampled_dash_trigger_distance: The distance threshold that triggers the sudden dash.
    """

    phase: int = ScriptPhase.INACTIVE
    sampled_trigger_distance: float = 0.0
    sampled_slow_move_velocity: float = 0.0
    sampled_slow_move_acceleration: float = 0.0
    sampled_dash_trigger_distance: float = 0.0


@dataclass
class HiddenAccelerationScript(PedestrianScript):
    """
    Configuration for the Hidden Acceleration script.

    The pedestrian waits for an initial distance threshold, then moves slowly into view.
    When a second (smaller) distance threshold is breached, the pedestrian suddenly
    dashes with maximum acceleration towards the target.

    Attributes:
        trigger_distance_range: Range to sample the distance to start moving slowly.
        dash_trigger_distance_range: Range to sample the distance to trigger the sudden dash.
        slow_move_velocity_range: Range for the target velocity in the slow phase.
        slow_move_acceleration_range: Range for the acceleration limit in the slow phase.
        target_y_position: The final y-coordinate the pedestrian aims to reach.
    """

    trigger_distance_range: Tuple[float, float]
    dash_trigger_distance_range: Tuple[float, float]
    slow_move_velocity_range: Tuple[float, float]
    slow_move_acceleration_range: Tuple[float, float]
    target_y_position: float = 4.0

    def reset_script_state(
        self,
        *,
        random_key: PRNGKeyArray,
        occluder_pos: Box,
    ) -> HiddenAccelerationState:
        """
        Initializes the state for the `HiddenAccelerationScript`.
        """
        keys = jr.split(random_key, 7)

        # Sample dynamic properties for the episode
        sampled_accel = sample_from_range(keys[0], self.pedestrian_max_acceleration)
        sampled_max_vel = sample_from_range(keys[1], self.pedestrian_max_velocity)
        # CHANGED: Distance based sampling
        sampled_initial_dist = sample_from_range(keys[2], self.trigger_distance_range)
        sampled_slow_vel = sample_from_range(keys[3], self.slow_move_velocity_range)
        sampled_slow_accel = sample_from_range(
            keys[4], self.slow_move_acceleration_range
        )
        sampled_dash_dist = sample_from_range(keys[5], self.dash_trigger_distance_range)

        ped_pos = get_pedestrian_init_position(keys[6], self, occluder_pos)

        ped_kinematics = KinematicState2D(
            position=ped_pos, velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
        )
        ped_shape = ModelCircle(radius=self.pedestrian_safe_distance)
        pedestrian_entity = Entity(kinematics=ped_kinematics, model_shape=ped_shape)

        return HiddenAccelerationState(
            pedestrian_entity=pedestrian_entity,
            initial_pedestrian_state=ped_kinematics,
            sampled_max_acceleration=sampled_accel,
            sampled_max_velocity=sampled_max_vel,
            sampled_trigger_distance=sampled_initial_dist,
            # Ensure slow-move velocity doesn't exceed the episode's max velocity
            sampled_slow_move_velocity=jnp.minimum(sampled_slow_vel, sampled_max_vel),
            sampled_slow_move_acceleration=sampled_slow_accel,
            sampled_dash_trigger_distance=sampled_dash_dist,
        )

    def execute_script_step(
        self,
        env_state: EnvironmentState,
        *,
        random_key: PRNGKeyArray,
        dt: float,
    ) -> HiddenAccelerationState:
        """
        Executes one step of the hidden acceleration logic.
        """
        script_state: HiddenAccelerationState = env_state.script_state
        ego_kinematics: KinematicState2D = env_state.ego_entity.kinematics
        ped_kinematics: KinematicState2D = script_state.pedestrian_entity.kinematics

        # --- State Transition Conditions ---
        distance_to_ped = ped_kinematics.position[0] - ego_kinematics.position[0]
        distance_positive = distance_to_ped > 0

        # Check if car has passed pedestrian longitudinally
        car_has_passed = ~distance_positive

        # 1. Trigger initial slow movement
        is_move_triggered = (
            (distance_to_ped < script_state.sampled_trigger_distance)
            & (script_state.phase == ScriptPhase.INACTIVE)
            & distance_positive
        )

        # 2. Trigger sudden dash
        # Condition: In slow move phase AND distance drops below dash threshold
        is_dash_triggered = (
            (distance_to_ped < script_state.sampled_dash_trigger_distance)
            & (script_state.phase == ScriptPhase.SLOW_MOVE)
            & distance_positive
        )

        has_reached_target = ped_kinematics.position[1] >= self.target_y_position

        is_stopped = jnp.abs(ped_kinematics.velocity[1]) <= 1e-3

        # --- State Machine Handlers ---
        def handle_inactive(state: HiddenAccelerationState):
            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: jax.lax.cond(
                    is_move_triggered,
                    lambda: state.replace(phase=ScriptPhase.SLOW_MOVE),
                    lambda: state,
                ),
            )

        def handle_slow_move(state: HiddenAccelerationState):
            # If car passed, STOP.
            # If dash triggered, dash.
            # Otherwise keep moving slowly.
            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(phase=ScriptPhase.STOPPING),
                lambda: jax.lax.cond(
                    is_dash_triggered,
                    lambda: state.replace(phase=ScriptPhase.SUDDEN_DASH),
                    lambda: state,
                ),
            )

        def handle_sudden_dash(state: HiddenAccelerationState):
            # If reached target, finish.
            # If car passed, STOP.
            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(phase=ScriptPhase.STOPPING),
                lambda: jax.lax.cond(
                    has_reached_target,
                    lambda: state.replace(phase=ScriptPhase.FINISHED),
                    lambda: state,
                ),
            )

        def handle_stopping(state: HiddenAccelerationState):
            return jax.lax.cond(
                is_stopped,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: state,
            )

        def handle_finished(state: HiddenAccelerationState):
            return state

        # --- Main Dispatch ---
        next_script_state = jax.lax.switch(
            script_state.phase,
            [
                handle_inactive,
                handle_slow_move,
                handle_sudden_dash,
                handle_finished,
                handle_stopping,
            ],
            script_state,
        )

        # --- Kinematics Update Logic ---
        def update_kinematics(
            state: HiddenAccelerationState, kinematics: KinematicState2D
        ):
            def stop_logic():
                return kinematics.replace(
                    velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
                )

            def slow_move_logic():
                # Bang-Bang / Deadbeat control for slow move to track target velocity precisely
                delta_v = state.sampled_slow_move_velocity - kinematics.velocity[1]
                req_accel = delta_v / dt
                ay = jnp.clip(
                    req_accel,
                    -state.sampled_slow_move_acceleration,
                    state.sampled_slow_move_acceleration,
                )
                accel = jnp.array([0.0, ay])
                return pointmass_kinematic_model(kinematics, accel, dt)

            def sudden_dash_logic():
                # Dash with maximum acceleration towards the max velocity.
                # Use Bang-Bang control: full throttle.
                delta_v = state.sampled_max_velocity - kinematics.velocity[1]
                req_accel = delta_v / dt

                ay = jnp.clip(
                    req_accel,
                    -state.sampled_max_acceleration,
                    state.sampled_max_acceleration,
                )
                accel = jnp.array([0.0, ay])

                # Predict next state
                next_kinematics = pointmass_kinematic_model(kinematics, accel, dt)

                return next_kinematics

            def stopping_logic():
                """
                Applies maximum braking to bring the pedestrian to a stop as quickly as possible.
                Used when the vehicle has passed but the pedestrian is still moving.
                """
                current_velocity_y = kinematics.velocity[1]

                # Decel against velocity direction
                sign_v = jnp.sign(current_velocity_y)
                is_moving = jnp.abs(current_velocity_y) > 0

                req_accel = -sign_v * state.sampled_max_acceleration

                # Check if we will stop (cross zero) in this step
                next_velocity = current_velocity_y + req_accel * dt

                will_stop = (jnp.sign(next_velocity) != sign_v) | (next_velocity == 0.0)

                def stop_now():
                    return kinematics.replace(
                        velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
                    )

                def brake():
                    accel = jnp.array([0.0, req_accel])
                    return pointmass_kinematic_model(kinematics, accel, dt)

                return jax.lax.cond(will_stop & is_moving, stop_now, brake)

            return jax.lax.switch(
                state.phase,
                [
                    stop_logic,  # INACTIVE
                    slow_move_logic,  # SLOW_MOVE
                    sudden_dash_logic,  # SUDDEN_DASH
                    stop_logic,  # FINISHED
                    stopping_logic,  # STOPPING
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
