from __future__ import annotations

from typing import Any

from jaxtyping import PRNGKeyArray
import jax.numpy as jnp
from flax.struct import dataclass

from cogni_drive.core.collision import Entity
from cogni_drive.core.common import KinematicState2D
from cogni_drive.core.geometry import ModelCircle
from cogni_drive.systems.environments.occluded_pedestrian.common import (
    EnvironmentState,
    BaseScript,
    BaseScriptState,
)


@dataclass
class NoPedestrianState(BaseScriptState):
    """The state for the `NoPedestrianScript`, which is minimal."""


@dataclass
class NoPedestrianScript(BaseScript):
    """A script representing a scenario with no pedestrian."""

    def reset_script_state(
        self,
        *,
        random_key: PRNGKeyArray,
        **kwargs: Any,
    ) -> NoPedestrianState:
        """
        Initializes the state for a no-pedestrian scenario.

        This function creates a "sentinel" pedestrian entity placed at infinity,
        ensuring that the data structure is consistent across all scenarios
        while being functionally absent from the scene.

        Args:
            script: The `NoPedestrianScript` configuration object.
            env_config: The main environment configuration.
            random_key: A JAX PRNG key (unused, for API consistency).

        Returns:
            An initialized `NoPedestrianState`.
        """

        # Create a sentinel pedestrian entity at an infinite position.
        ped_pos = jnp.full(2, jnp.inf)
        ped_kinematics = KinematicState2D(
            position=ped_pos, velocity=jnp.zeros(2), acceleration=jnp.zeros(2)
        )
        # A zero-radius shape ensures no collisions.
        ped_shape = ModelCircle(radius=0.0)
        pedestrian_entity = Entity(kinematics=ped_kinematics, model_shape=ped_shape)

        return NoPedestrianState(
            pedestrian_entity=pedestrian_entity, initial_pedestrian_state=ped_kinematics
        )

    def execute_script_step(
        self,
        env_state: EnvironmentState,
        *,
        random_key: PRNGKeyArray,
        **kwargs: Any,
    ) -> NoPedestrianState:
        """
        Executes a step for the no-pedestrian scenario.

        This is a no-op, as there is no pedestrian to update. It simply returns
        the state from the previous step.

        Args:
            script: The `NoPedestrianScript` configuration object.
            env_state: The current environment state.
            env_config: The main environment configuration.
            random_key: A JAX PRNG key (unused, for API consistency).

        Returns:
            The unchanged `NoPedestrianState`.
        """
        return env_state.script_state
