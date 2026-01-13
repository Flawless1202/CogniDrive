"""A simulation environment for an ego vehicle passing an occluded pedestrian.

This module implements the environment for the occluded pedestrian scenario. It
features an ego vehicle, a static occluder, and a pedestrian who may be hidden.
The pedestrian's behavior is reactive: they begin to walk into the ego's path
if the ego vehicle gets too close, creating a critical decision-making challenge.

The implementation is JAX-native, with all simulation logic encapsulated within
the `Environment` class methods.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple, SupportsFloat

import numpy as np
import gymnasium as gym
from gymnasium.core import ActType, ObsType
from gymnasium import spaces
from jaxtyping import PRNGKeyArray
import jax
import jax.numpy as jnp
import jax.random as jr
from flax.struct import dataclass

from cogni_drive.core.collision import (
    Entity,
    create_static_entity_from_shape,
    do_entities_collide,
)
from cogni_drive.core.common import KinematicState2D
from cogni_drive.core.geometry import (
    Box,
    ModelRectangle,
    Polygon,
    is_line_of_sight_clear,
    rotate_and_translate,
)
from cogni_drive.core.kinematic_models import pointmass_kinematic_model
from cogni_drive.interfaces.action import CommandedAcceleration2D
from cogni_drive.interfaces.environment import Environment as BaseEnvironment
from cogni_drive.systems.environments.occluded_pedestrian.common import (
    BaseScript,
    EnvironmentState,
    Sensation,
)


@dataclass
class Environment(BaseEnvironment):
    """
    A JAX-native simulation environment for an occluded pedestrian scenario.

    This environment simulates an ego vehicle driving past a static occluder,
    behind which a pedestrian might be present. The pedestrian's behavior is
    governed by a modular "script" system, allowing for a variety of
    programmatic scenarios to be tested.

    The class methods are designed as pure functions (`classmethod`) that operate
    on an explicit state object, making the simulation compatible with JAX
    transformations like `jax.jit`.

    Attributes:
        initial_state: The initial kinematic state of the ego vehicle.
        ego_width: The width of the ego vehicle in meters.
        ego_height: The height (length) of the ego vehicle in meters.
        occluder_pos: The bounding box `(x_min, y_min, x_max, y_max)` of the
            rectangular occluder.
        dt: The simulation time step in seconds.
        ego_max_x: The maximum x-coordinate the ego vehicle can reach before
            the episode is truncated.
    """

    initial_state: KinematicState2D
    ego_width: float
    ego_height: float
    occluder_pos: Box
    dt: float
    script: BaseScript
    ego_max_x: float = 40.0
    pedestrian_observation_noise_std: float = 0.0

    def reset(
        self, *, random_key: PRNGKeyArray
    ) -> Tuple[EnvironmentState, Sensation, Dict[str, Any]]:
        """
        Resets the environment to an initial state for a given script.

        This method is fully JIT-compatible. It initializes the ego vehicle,
        the occluder, and then delegates the initialization of the pedestrian's
        state to the provided script's `reset_script_state` implementation.

        Args:
            random_key: A JAX PRNG key for all stochastic operations.

        Returns:
            A tuple containing the initial `EnvironmentState`, the initial
            `Sensation` for the agent, and an empty info dictionary.
        """
        assert random_key is not None, "A random key must be provided."

        sensation_key, reset_key = jax.random.split(random_key)

        # Step 1: Create ego entity.
        ego_kinematics = self.initial_state
        ego_shape = ModelRectangle(width=self.ego_width, height=self.ego_height)
        ego_entity = Entity(kinematics=ego_kinematics, model_shape=ego_shape)

        # Step 2: Create occluder entity and its static world shape.
        x1, y1, x2, y2 = self.occluder_pos
        occluder_polygon = Polygon(
            vertices=jnp.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        )
        occluder_entity = create_static_entity_from_shape(occluder_polygon)
        occluder_world_shape = rotate_and_translate(
            shape=occluder_entity.model_shape,
            angle=occluder_entity.kinematics.heading,
            translation=occluder_entity.kinematics.position,
        )

        # Step 3: Initialize the script's state.
        # The logic for placing the pedestrian (or not) is delegated to the
        # script's specific `reset_script_state` implementation.
        script_state = self.script.reset_script_state(
            random_key=reset_key, occluder_pos=self.occluder_pos
        )

        # Step 4: Construct the initial environment state.
        state = EnvironmentState(
            ego_entity=ego_entity,
            occluder_entity=occluder_entity,
            occluder_world_shape=occluder_world_shape,
            script_state=script_state,
            is_conflict=False,
            is_achieved=False,
        )

        sensation = self._get_sensation(state, random_key=sensation_key)

        return state, sensation, {}

    def step(
        self,
        state: EnvironmentState,
        action: CommandedAcceleration2D,
        *,
        random_key: PRNGKeyArray | None = None,
    ) -> Tuple[EnvironmentState, Sensation, float, bool, bool, Dict[str, Any]]:
        """
        Advances the environment by one time step.

        This function updates the ego vehicle based on the provided action,
        and delegates the update of the pedestrian's state to the active
        script's `execute_script_step` implementation. It then calculates
        reward and termination conditions.

        Args:
            state: The current `EnvironmentState`.
            action: The `CommandedAcceleration2D` to be applied to the ego vehicle.
            random_key: An optional JAX PRNG key for stochastic script behaviors.

        Returns:
            A tuple containing:
                - next_state: The new `EnvironmentState` after the step.
                - sensation: The sensation from the new state.
                - reward: A scalar feedback signal.
                - terminated: A boolean flag indicating if the episode has ended
                  due to a terminal condition (e.g., collision).
                - truncated: A boolean flag indicating if the episode was cut
                  short (e.g., driving out of bounds).
                - info: A dictionary with auxiliary diagnostic information.
        """
        # The random key is required for any script with stochastic behavior.
        assert (
            random_key is not None
        ), "A random key must be provided to step the environment."
        sensation_key, script_key = jax.random.split(random_key)

        # Step 1: Update pedestrian state by dispatching to the active script.
        next_script_state = self.script.execute_script_step(
            state, random_key=script_key, dt=self.dt
        )

        # Step 2: Update ego kinematics based on the agent's action.
        next_ego_kinematics = pointmass_kinematic_model(
            state.ego_entity.kinematics, action, dt=self.dt
        )

        # Step 3: Create the next state and sensation.
        next_state: EnvironmentState = state.replace(
            ego_entity=state.ego_entity.replace(kinematics=next_ego_kinematics),
            script_state=next_script_state,
        )
        sensation = self._get_sensation(next_state, random_key=sensation_key)

        # Step 4: Calculate the reward and termination status.
        reward, terminated, truncated = self._calculate_reward_and_termination(
            next_state=next_state, sensation=sensation, action=action
        )

        # Update final state flags for conflict and goal achievement.
        next_state = next_state.replace(
            is_conflict=sensation.conflict_status,
            is_achieved=(
                truncated
                # & (jnp.abs(next_ego_kinematics.position[1]) < cfg.max_lane_deviation)
            ),
        )

        return next_state, sensation, reward, terminated, truncated, {}

    def _calculate_reward_and_termination(
        self,
        next_state: EnvironmentState,
        sensation: Sensation,
        action: CommandedAcceleration2D,
    ) -> Tuple[float, bool, bool]:
        """
        Calculates the reward and termination signals for the current step.
        """
        # 1. Collision Penalty: A large, sparse penalty for any collision.
        collision_penalty = jax.lax.cond(
            sensation.conflict_status, lambda: -100.0, lambda: 0.0
        )
        next_ego_kinematics: KinematicState2D = next_state.ego_entity.kinematics

        # 2. Proximity Penalty: Penalizes being too close to a visible pedestrian.
        def _proximity_penalty_func() -> float:
            """Calculates a penalty based on inverse squared distance."""
            ped_pos = next_state.script_state.pedestrian_entity.kinematics.position
            ego_pos = next_ego_kinematics.position
            distance_sq = jnp.sum(jnp.square(ped_pos - ego_pos))

            safe_dist_sq = 3.0**2
            penalty = -1.0 * (safe_dist_sq / (distance_sq + 1e-6) - 1.0)
            return jax.lax.select(distance_sq < safe_dist_sq, penalty, 0.0)

        proximity_penalty = jax.lax.cond(
            sensation.pedestrian_visible, _proximity_penalty_func, lambda: 0.0
        )

        # 3. Lane Keeping Penalty: Penalizes quadratic deviation from the lane center.
        lane_keeping_penalty = -0.1 * (next_ego_kinematics.position[1] ** 2)

        # 4. Progress Reward: Rewards maintaining forward velocity.
        progress_reward = 0.01 * jnp.minimum(
            next_ego_kinematics.velocity[0], self.initial_state.velocity[0]
        )

        # 5. Time Penalty: A small constant penalty to encourage efficiency.
        time_penalty = -0.01

        # 6. Control Effort Penalty: Penalizes large accelerations for smoothness.
        control_effort_penalty = -0.01 * (action[0] ** 2 + action[1] ** 2)

        reward = (
            collision_penalty
            + proximity_penalty
            + lane_keeping_penalty
            + progress_reward
            + time_penalty
            + control_effort_penalty
        )

        # Termination: episode ends if a collision occurs.
        terminated = sensation.conflict_status
        # Truncation: episode ends if the ego drives past the scenario boundary.
        truncated = next_ego_kinematics.position[0] > self.ego_max_x

        return reward, terminated, truncated

    def _get_sensation(
        self, state: EnvironmentState, *, random_key: PRNGKeyArray
    ) -> Sensation:
        """
        Computes the sensation for the current environment state.

        This method derives high-level observable information (like visibility
        and collisions) from the raw simulation state.

        Args:
            state: The current `EnvironmentState` of the environment.

        Returns:
            The computed `Sensation` for the given state.
        """
        ego_kinematics: KinematicState2D = state.ego_entity.kinematics
        ped_kinematics: KinematicState2D = (
            state.script_state.pedestrian_entity.kinematics
        )

        pedestrian_is_present = jnp.isfinite(ped_kinematics.position).all()

        # Check for a clear line of sight between ego and pedestrian.
        pedestrian_visible = pedestrian_is_present & is_line_of_sight_clear(
            ego_kinematics.position,
            ped_kinematics.position,
            state.occluder_world_shape,
        )

        # The observed position is the true position if visible, otherwise infinity.
        def get_noisy_position():
            noise = (
                jax.random.normal(random_key, shape=(2,))
                * self.pedestrian_observation_noise_std
            )
            return ped_kinematics.position + noise

        observed_ped_pos = jax.lax.cond(
            pedestrian_visible,
            get_noisy_position,
            lambda: jnp.full(2, jnp.inf),
        )

        # Occlusion is resolved if the pedestrian is visible now, or if their
        # initial spawn point is visible (even if they have moved).
        is_occlusion_resolved = pedestrian_visible | is_line_of_sight_clear(
            ego_kinematics.position,
            state.script_state.initial_pedestrian_state.position,
            state.occluder_world_shape,
        )

        # Check for collisions with both the occluder and the pedestrian.
        conflict_with_occluder = do_entities_collide(
            state.ego_entity, state.occluder_entity, self.dt
        )
        conflict_with_pedestrian = jax.lax.cond(
            pedestrian_is_present,
            lambda: do_entities_collide(
                state.ego_entity, state.script_state.pedestrian_entity, self.dt
            ),
            lambda: False,
        )
        conflict_status = conflict_with_occluder | conflict_with_pedestrian

        return Sensation(
            ego_kinematics=ego_kinematics,
            pedestrian_position=observed_ped_pos,
            occluder_shape=state.occluder_world_shape,
            pedestrian_visible=pedestrian_visible,
            is_occlusion_resolved=is_occlusion_resolved,
            conflict_status=conflict_status,
        )


class GymEnvironment(gym.Env):
    """A Gymnasium wrapper for the occluded pedestrian environment.

    This wrapper adapts the JAX-based stateless environment to the stateful,
    procedural interface required by Gymnasium, making it compatible with standard
    RL libraries. It defines the action and observation spaces and converts the
    environment's `Sensation` into a NumPy-based observation array.
    """

    # Class-level cache to store compiled functions across all environment instances
    _jit_cache: Dict[int, Tuple[Any, Any]] = {}
    _cache_populated = False

    def __init__(self, env_cfg: Environment):
        """Initializes the Gymnasium wrapper.

        Args:
            env: The static configuration for the environment.
        """
        self.init_action_and_observation_spaces()

        self.env_cfg = env_cfg
        self.state: EnvironmentState | None = None
        self._jax_random_key = None
        self.current_env = None
        self.current_script_idx = 0

        # Populate the class-level cache only once
        if not GymEnvironment._cache_populated:
            scripts = (
                env_cfg.script if isinstance(env_cfg.script, list) else [env_cfg.script]
            )

            for i, script in enumerate(scripts):
                # Create a specialized environment instance for this script
                env_variant = env_cfg.replace(script=script)

                # Compile functions
                # Note: We bind the method to the specific env_variant instance.
                # Since env_variant is a frozen dataclass (Pytree), this is safe/correct for JAX.
                reset_fn = jax.jit(env_variant.reset)
                step_fn = jax.jit(env_variant.step)

                # Optional: Trigger a warm-up compilation here if desired,
                # but just sharing the jit object is usually enough to fix the redundancy.

                GymEnvironment._jit_cache[i] = (reset_fn, step_fn)

            GymEnvironment._cache_populated = True

    @property
    def jax_random_key(self) -> PRNGKeyArray:
        if self._jax_random_key is None:
            self._jax_random_key = jr.PRNGKey(42)
        return self._jax_random_key

    @jax_random_key.setter
    def jax_random_key(self, value: PRNGKeyArray):
        self._jax_random_key = value

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:  # type: ignore
        """Resets the environment to an initial state.

        This method splits the internal PRNG key, using one part for the reset
        operation and updating the internal key state with the other part. The
        new environment state is stored internally.

        Returns:
            A tuple containing the initial sensation and an info dictionary.
        """
        if seed is not None:
            self.jax_random_key = jr.PRNGKey(seed)

        self.jax_random_key, reset_key = jr.split(self.jax_random_key)

        if isinstance(self.env_cfg.script, list):
            reset_key, select_key = jr.split(reset_key, 2)
            script_idx_jax = jax.random.randint(
                select_key, shape=(1,), minval=0, maxval=len(self.env_cfg.script)
            )
            # Convert JAX array to standard Python int for list indexing
            self.current_script_idx = int(script_idx_jax[0])
            script = self.env_cfg.script[self.current_script_idx]
        else:
            self.current_script_idx = 0
            script = self.env_cfg.script

        self.current_env: Environment = self.env_cfg.replace(script=script)

        # Use the pre-compiled reset function from the class-level cache
        reset_fn, _ = GymEnvironment._jit_cache[self.current_script_idx]
        self.state, sensation, info = reset_fn(random_key=reset_key)

        observation = self.normalize_observation(
            self.sensation_to_observation(sensation)
        )
        return np.array(observation), info

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Advances the environment by one timestep.

        This method splits the internal PRNG key and uses the current internal
        state to perform a step. The resulting new state is stored internally,
        and the other environment outputs are returned.

        Args:
            action: The action submitted by the agent.

        Returns:
            A tuple containing:
                sensation: The sensation from the new state.
                reward: A scalar feedback signal.
                terminated: A boolean flag indicating if the episode has ended.
                truncated: A boolean flag indicating if the episode was cut short.
                info: A dictionary with auxiliary diagnostic information.
        """
        if self.state is None:
            raise RuntimeError("Cannot step in an environment that has not been reset.")

        self.jax_random_key, step_key = jr.split(self.jax_random_key)

        # Use the pre-compiled step function from the class-level cache
        _, step_fn = GymEnvironment._jit_cache[self.current_script_idx]

        (
            self.state,
            sensation,
            reward,
            terminated,
            truncated,
            info,
        ) = step_fn(state=self.state, action=action, random_key=step_key)

        observation = self.sensation_to_observation(sensation)

        is_out_of_bounds = not self.observation_space.contains(observation)
        truncated = truncated | is_out_of_bounds

        observation = np.clip(
            observation, self.observation_space.low, self.observation_space.high
        )

        observation = self.normalize_observation(observation)

        return (
            np.array(observation),
            np.array(reward),
            np.array(terminated),
            np.array(truncated),
            info,
        )

    def normalize_observation(self, observation: ObsType) -> ObsType:
        low = self.observation_space.low
        high = self.observation_space.high

        return ((observation - low) / (high - low)) * 2.0 - 1.0

    def init_action_and_observation_spaces(self) -> None:
        """Defines the action and observation spaces for the environment."""
        # Define the action space as a continuous 2D box representing
        # accelerations in the x and y directions.
        max_acc = 5.0
        self.action_space = spaces.Box(
            low=np.array([-max_acc, -max_acc]),
            high=np.array([max_acc, max_acc]),
            dtype=np.float32,
        )

        # Define the 13-dimensional observation space with realistic bounds to
        # match the output of `sensation_to_observation`.
        self.observation_space = spaces.Box(
            low=np.array(
                [
                    # ego_state (5 dims: y_pos, vx, vy, width, height)
                    -20.0,
                    0.0,
                    -10.0,
                    0.0,
                    0.0,
                    # occluder_rel_pos (4 dims: rel_x1,y1, rel_x2,y2)
                    -70.0,
                    -40.0,
                    -70.0,
                    -40.0,
                    # ped_rel_pos (2 dims)
                    -70.0,
                    -40.0,
                    # ped_visible (1 dim)
                    0.0,
                    # is_occlusion_resolved (1 dim)
                    0.0,
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    # ego_state (5 dims)
                    20.0,
                    20.0,
                    10.0,
                    6.0,
                    4.0,
                    # occluder_rel_pos (4 dims)
                    70.0,
                    40.0,
                    70.0,
                    40.0,
                    # ped_rel_pos (2 dims)
                    60.0,
                    40.0,
                    # ped_visible (1 dim)
                    1.0,
                    # is_occlusion_resolved (1 dim)
                    1.0,
                ],
                dtype=np.float32,
            ),
        )

    def sensation_to_observation(self, sensation: Sensation) -> ObsType:
        """Converts a Sensation object into a structured observation vector.

        This method implements the feature engineering logic defined by the user.

        Args:
            sensation: The raw sensation object from the underlying environment.

        Returns:
            A 13-dimensional NumPy array representing the structured observation.
        """
        ego_kinematics = sensation.ego_kinematics

        # Ego state includes y-position, full velocity, and vehicle dimensions.
        ego_state = jnp.concatenate(
            [
                ego_kinematics.position[1][None],  # y-position
                ego_kinematics.velocity,
                jnp.array([self.current_env.ego_width, self.current_env.ego_height]),
            ],
            axis=-1,
        )  # Shape: (5,)

        # Relative position of the occluder's bounding box corners to the ego vehicle.
        occluder_rel_pos = (
            ego_kinematics.position
            - sensation.occluder_shape.bounding_box.reshape(-1, 2)
        ).flatten()  # Shape: (4,)

        # Boolean flags indicating pedestrian visibility and occlusion resolution.
        ped_visible = sensation.pedestrian_visible.astype(jnp.float32)[None]
        is_occlusion_resolved = sensation.is_occlusion_resolved.astype(jnp.float32)[
            None
        ]  # Shape: (1,) each

        # Relative position of the pedestrian; a sentinel value is used if not visible.
        # jax.lax.cond is used to make the logic JIT-compatible.
        # ped_rel_pos = jax.lax.cond(
        #     sensation.pedestrian_visible,
        #     lambda: ego_kinematics.position - sensation.pedestrian_position,
        #     lambda: jnp.array([-70.0, -40.0]),
        # )  # Shape: (2,)
        if sensation.pedestrian_visible:
            ped_rel_pos = ego_kinematics.position - sensation.pedestrian_position
        else:
            ped_rel_pos = jnp.array([-70.0, -40.0])

        # Concatenate all features into the final observation vector.
        observation_vector = jnp.concatenate(
            [
                ego_state,
                occluder_rel_pos,
                ped_rel_pos,
                ped_visible,
                is_occlusion_resolved,
            ],
            axis=-1,
        )  # Total shape: (13,)

        return np.asarray(observation_vector)

    def observation_to_sensation(self, observation: ObsType) -> Sensation:
        """This method is not used in the current RL workflow."""
        raise NotImplementedError
