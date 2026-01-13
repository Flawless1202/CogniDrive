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
    """Defines the phases of the feint and retreat behavior state machine."""

    INACTIVE = 0
    FEINT_MOVE = 1
    RETREATING = 2
    FINISHED = 3
    STOPPING = 4


@dataclass
class FeintAndRetreatState(PedestrianScriptState):
    """
    Dynamic state for the `FeintAndRetreatScript`.

    Attributes:
        phase: The current phase of the state machine.
        sampled_max_acceleration: The pedestrian's max acceleration for this episode.
        sampled_max_velocity: The pedestrian's max velocity for this episode.
        sampled_feint_velocity: The pedestrian's target velocity during the feint.
        sampled_trigger_distance: The distance threshold to start the feint maneuver.
        sampled_retreat_trigger_distance: The distance threshold that scares the pedestrian
            into retreating.
    """

    phase: int = ScriptPhase.INACTIVE
    sampled_feint_target_y: float = 0.0
    sampled_trigger_distance: float = 0.0
    sampled_retreat_trigger_distance: float = 0.0


@dataclass
class FeintAndRetreatScript(PedestrianScript):
    """
    Configuration for the Feint and Retreat script.

    The pedestrian waits for a safe distance, starts moving forward (feint), but if
    the distance drops below a critical threshold (car gets too close), it panics
    and retreats to the start.

    Attributes:
        trigger_distance_range: Range to sample the distance to start the feint move.
        retreat_trigger_distance_range: Range to sample the distance to trigger the retreat.
        feint_target_y_range: Range to sample the target y-position for the feint.
            The pedestrian will walk to this point and wait if retreat is not yet triggered.
    """

    trigger_distance_range: Tuple[float, float]
    retreat_trigger_distance_range: Tuple[float, float]
    feint_target_y_range: Tuple[float, float]

    def reset_script_state(
        self,
        *,
        random_key: PRNGKeyArray,
        occluder_pos: Box,
    ) -> FeintAndRetreatState:
        """
        Initializes the state for the `FeintAndRetreatScript`.
        """
        keys = jr.split(random_key, 6)

        # Sample dynamic properties for the episode
        sampled_accel = sample_from_range(keys[0], self.pedestrian_max_acceleration)
        sampled_max_vel = sample_from_range(keys[1], self.pedestrian_max_velocity)
        sampled_trigger_dist = sample_from_range(keys[2], self.trigger_distance_range)
        sampled_retreat_dist = sample_from_range(
            keys[3], self.retreat_trigger_distance_range
        )
        sampled_feint_target_y = sample_from_range(keys[4], self.feint_target_y_range)

        ped_pos = get_pedestrian_init_position(keys[5], self, occluder_pos)

        ped_kinematics = KinematicState2D(
            position=ped_pos, velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
        )
        ped_shape = ModelCircle(radius=self.pedestrian_safe_distance)
        pedestrian_entity = Entity(kinematics=ped_kinematics, model_shape=ped_shape)

        return FeintAndRetreatState(
            pedestrian_entity=pedestrian_entity,
            initial_pedestrian_state=ped_kinematics,
            sampled_max_acceleration=sampled_accel,
            sampled_max_velocity=sampled_max_vel,
            sampled_feint_target_y=sampled_feint_target_y,
            sampled_trigger_distance=sampled_trigger_dist,
            sampled_retreat_trigger_distance=sampled_retreat_dist,
        )

    def execute_script_step(
        self,
        env_state: EnvironmentState,
        *,
        random_key: PRNGKeyArray,
        dt: float,
    ) -> FeintAndRetreatState:
        """
        Executes one step of the feint and retreat logic.
        """
        script_state: FeintAndRetreatState = env_state.script_state
        ego_kinematics: KinematicState2D = env_state.ego_entity.kinematics
        ped_kinematics: KinematicState2D = script_state.pedestrian_entity.kinematics

        # --- State Transition Conditions ---
        distance_to_ped = ped_kinematics.position[0] - ego_kinematics.position[0]

        # Distance logic
        distance_positive = distance_to_ped > 0

        # Check if car has passed pedestrian longitudinally
        car_has_passed = ~distance_positive

        # 1. Trigger Feint Move
        # Trigger when car is within the trigger distance
        is_feint_triggered = (
            (distance_to_ped < script_state.sampled_trigger_distance)
            & (script_state.phase == ScriptPhase.INACTIVE)
            & distance_positive
        )

        # 2. Trigger Retreat
        # If during feint, distance drops below critical threshold -> PANIC & RETREAT
        is_retreat_triggered = (
            (distance_to_ped < script_state.sampled_retreat_trigger_distance)
            & (script_state.phase == ScriptPhase.FEINT_MOVE)
            & distance_positive
        )

        # 3. Successful Crossing (Fake Feint)
        # If pedestrian moves significantly past the feint target without retreating,
        # they just cross. (e.g. 2 meters past target)
        has_crossed_too_far = ped_kinematics.position[1] >= (
            script_state.sampled_feint_target_y + 2.0
        )

        # 4. Retreat Finished (Back at start)
        is_back_at_start = (
            ped_kinematics.position[1]
            <= script_state.initial_pedestrian_state.position[1]
        ) & (script_state.phase == ScriptPhase.RETREATING)

        # --- State Machine Handlers ---
        def handle_inactive(state: FeintAndRetreatState):
            return jax.lax.cond(
                car_has_passed,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: jax.lax.cond(
                    is_feint_triggered,
                    lambda: state.replace(phase=ScriptPhase.FEINT_MOVE),
                    lambda: state,
                ),
            )

        def handle_feint_move(state: FeintAndRetreatState):
            # Transitions:
            # 1. Car passed -> FINISHED
            # 2. Retreat triggered -> RETREATING
            # 3. Crossed too far -> FINISHED
            return jax.lax.cond(
                car_has_passed | has_crossed_too_far,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: jax.lax.cond(
                    is_retreat_triggered,
                    lambda: state.replace(phase=ScriptPhase.RETREATING),
                    lambda: state,
                ),
            )

        def handle_retreating(state: FeintAndRetreatState):
            # Transitions:
            # 1. Back at start -> FINISHED
            # 2. Car passed -> FINISHED
            return jax.lax.cond(
                is_back_at_start | car_has_passed,
                lambda: state.replace(phase=ScriptPhase.FINISHED),
                lambda: state,
            )

        def handle_finished(state: FeintAndRetreatState):
            return state

        # --- Main Dispatch ---
        next_script_state = jax.lax.switch(
            script_state.phase,
            [handle_inactive, handle_feint_move, handle_retreating, handle_finished],
            script_state,
        )

        # --- Kinematics Update Logic ---
        def update_kinematics(
            state: FeintAndRetreatState, kinematics: KinematicState2D
        ):
            def stop_logic():
                return kinematics.replace(
                    velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
                )

            def feint_move_logic():
                # Move forward towards the feint target using Bang-Bang
                # If we are already at the target, stay there (wait for retreat trigger).
                dist_to_target = state.sampled_feint_target_y - kinematics.position[1]

                # If we are close enough or passed, stop and wait.
                at_target = dist_to_target <= 0

                def move_forward():
                    delta_v = state.sampled_max_velocity - kinematics.velocity[1]
                    req_accel = delta_v / dt
                    ay = jnp.clip(
                        req_accel,
                        -state.sampled_max_acceleration,
                        state.sampled_max_acceleration,
                    )
                    accel = jnp.array([0.0, ay])
                    next_k = pointmass_kinematic_model(kinematics, accel, dt)

                    # Check overshoot of feint target
                    will_overshoot = next_k.position[1] >= state.sampled_feint_target_y

                    def stop_at_target():
                        return kinematics.replace(
                            position=jnp.array(
                                [kinematics.position[0], state.sampled_feint_target_y]
                            ),
                            velocity=jnp.zeros(2),
                            acceleration=jnp.zeros(2),
                        )

                    return jax.lax.cond(will_overshoot, stop_at_target, lambda: next_k)

                def wait_at_target():
                    return kinematics.replace(
                        velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
                    )

                return jax.lax.cond(at_target, wait_at_target, move_forward)

            def retreating_logic():
                # Retreat towards the starting position with max acceleration
                # Target is negative max velocity
                delta_v = -state.sampled_max_velocity - kinematics.velocity[1]
                req_accel = delta_v / dt
                ay = jnp.clip(
                    req_accel,
                    -state.sampled_max_acceleration,
                    state.sampled_max_acceleration,
                )
                accel = jnp.array([0.0, ay])

                # Predict next state to check for overshoot at start line
                next_k = pointmass_kinematic_model(kinematics, accel, dt)

                initial_y = state.initial_pedestrian_state.position[1]
                will_overshoot_start = next_k.position[1] <= initial_y

                def perfect_stop_at_start():
                    # If we overshoot start line while retreating, stop exactly there.
                    return kinematics.replace(
                        position=jnp.array([kinematics.position[0], initial_y]),
                        velocity=jnp.zeros(2),
                        acceleration=jnp.zeros(2),
                    )

                return jax.lax.cond(
                    will_overshoot_start, perfect_stop_at_start, lambda: next_k
                )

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
                    feint_move_logic,  # FEINT_MOVE
                    retreating_logic,  # RETREATING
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
