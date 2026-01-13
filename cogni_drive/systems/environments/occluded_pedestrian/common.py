"""A simulation environment for an ego vehicle passing an occluded pedestrian.

This module implements the environment for the occluded pedestrian scenario. It
features an ego vehicle, a static occluder, and a pedestrian who may be hidden.
The pedestrian's behavior is reactive: they begin to walk into the ego's path
if the ego vehicle gets too close, creating a critical decision-making challenge.

The implementation is JAX-native, with all simulation logic encapsulated within
the `Environment` class methods.
"""

from __future__ import annotations

from typing import Tuple, Any

from jaxtyping import PRNGKeyArray
from flax.struct import dataclass

from cogni_drive.core.collision import Entity
from cogni_drive.core.common import BooleanFlag, KinematicState2D, Position2D
from cogni_drive.core.geometry import Box, Polygon
from cogni_drive.interfaces.environment import EnvironmentState as BaseEnvironmentState
from cogni_drive.interfaces.sensation import Sensation as BaseSensation


@dataclass
class Sensation(BaseSensation):
    """
    Represents the observable information provided to the agent at each timestep.

    Attributes:
        ego_kinematics: The full kinematic state (position, velocity, etc.) of
            the ego vehicle.
        pedestrian_position: The observed 2D position of the pedestrian. This
            will be a sentinel value (e.g., infinity) if the pedestrian is
            occluded or not present in the scene.
        occluder_shape: The world-space polygon representing the occluder.
        pedestrian_visible: A boolean flag indicating if there is a clear line
            of sight to the pedestrian from the ego vehicle.
        is_occlusion_resolved: A boolean flag indicating if the initial
            position of the pedestrian is visible, effectively resolving the
            "ghost" location.
        conflict_status: A boolean flag indicating if the ego vehicle is
            currently in a collision state with any object.
    """

    ego_kinematics: KinematicState2D
    pedestrian_position: Position2D
    occluder_shape: Polygon
    pedestrian_visible: BooleanFlag
    is_occlusion_resolved: BooleanFlag
    conflict_status: BooleanFlag


@dataclass
class EnvironmentState(BaseEnvironmentState):
    """
    The dynamic state of the occluded pedestrian environment.

    Attributes:
        ego_entity: The `Entity` representing the ego vehicle.
        occluder_entity: The `Entity` representing the static occluder.
        occluder_world_shape: The pre-computed world-space polygon of the
            occluder, cached for efficiency.
        script: The static `BaseScript` instance defining the pedestrian's
            behavior for the current episode.
        script_state: The dynamic `BaseScriptState` for the active script,
            which includes the pedestrian entity.
        is_conflict: A flag indicating if a collision has occurred.
        is_achieved: A flag indicating if the goal has been achieved.
    """

    ego_entity: Entity
    occluder_entity: Entity
    occluder_world_shape: Polygon
    script_state: BaseScriptState
    is_conflict: BooleanFlag
    is_achieved: BooleanFlag


@dataclass
class BaseScriptState:
    """
    Base class for the dynamic state of a pedestrian script.

    This class holds all the variables for a script that change over time
    during an episode.

    Attributes:
        pedestrian_entity: The `Entity` representing the pedestrian, which
            contains its kinematic state and physical shape.
        initial_kinematics: The initial kinematic state of the pedestrian at
            the beginning of the episode. Stored for reference by scripts.
    """

    pedestrian_entity: Entity
    initial_pedestrian_state: KinematicState2D


@dataclass
class PedestrianScriptState(BaseScriptState):
    sampled_trigger_distance: float = 0.0
    sampled_max_acceleration: float = 0.0
    sampled_max_velocity: float = 0.0


@dataclass
class BaseScript:
    """
    Base class for the static configuration and behavior of a pedestrian script.

    Each specific pedestrian behavior (e.g., Hesitation, Dash) is defined by a
    subclass of `BaseScript`. This object holds all the static parameters for
    that behavior. The class itself provides the link to the correct state
    representation.

    The core logic for the script is implemented in functions registered with
    the `execute_script_step` and `reset_script_state` dispatchers, which
    dispatch based on the type of this script object.
    """

    def reset_script_state(
        self,
        *,
        random_key: PRNGKeyArray,
        **kwargs: Any,
    ) -> BaseScriptState:
        """
        Initializes and returns the state for a given script.

        This is a singledispatch function that delegates to a specific
        implementation based on the concrete type of the `script` object.

        Args:
            script: The script object containing static configuration.
            env_config: The main environment configuration.
            random_key: A JAX PRNG key for any stochastic initialization.

        Returns:
            An initialized state object for the given script.
        """
        raise NotImplementedError(
            f"No reset method implemented for script type: {type(self)}."
        )

    def execute_script_step(
        self,
        env_state: EnvironmentState,
        *,
        random_key: PRNGKeyArray,
        **kwargs: Any,
    ) -> BaseScriptState:
        """
        Computes the next state of a script for a single time step.

        This is a singledispatch function that delegates to a specific
        implementation based on the concrete type of the `script` object. It
        encapsulates the core logic of the pedestrian's behavior.

        Args:
            script: The script object containing static configuration.
            env_state: The current state of the main environment.
            env_config: The configuration of the main environment.
            random_key: A JAX PRNG key for any stochastic operations.

        Returns:
            The updated script state for the next time step.
        """
        # Default behavior: If no specific script is matched, the pedestrian remains static.
        raise NotImplementedError(f"No script matched for script type: {type(self)}.")


@dataclass
class PedestrianScript(BaseScript):
    """
    Base class for scripts that include a pedestrian.

    This class adds common physical and behavioral attributes that are shared
    across all scenarios involving a pedestrian.

    Attributes:
        pedestrian_x_offset: A tuple `(min, max)` defining the range for the
            pedestrian's starting x-position offset from the occluder's edge.
        pedestrian_init_velocity: A tuple `(min, max)` defining the range for
            the pedestrian's target cruising y-velocity.
        pedestrian_max_acceleration: A tuple `(min, max)` defining the range
            for the pedestrian's maximum absolute acceleration.
        pedestrian_max_velocity: A tuple `(min, max)` defining the range for
            the pedestrian's maximum absolute velocity.
        pedestrian_safe_distance: The safety radius around the pedestrian for
            collision checking.
    """

    pedestrian_x_offset: Tuple[float, float]
    pedestrian_init_velocity: Tuple[float, float]
    pedestrian_max_acceleration: Tuple[float, float]
    pedestrian_max_velocity: Tuple[float, float]
    pedestrian_safe_distance: float

    def reset_script_state(
        self,
        *,
        random_key: PRNGKeyArray,
        occluder_pos: Box,
        **kwargs: Any,
    ) -> BaseScriptState:
        """
        Initializes and returns the state for a given script.

        This is a singledispatch function that delegates to a specific
        implementation based on the concrete type of the `script` object.

        Args:
            script: The script object containing static configuration.
            env_config: The main environment configuration.
            random_key: A JAX PRNG key for any stochastic initialization.

        Returns:
            An initialized state object for the given script.
        """
        raise NotImplementedError(
            f"No reset method implemented for script type: {type(self)}."
        )

    def execute_script_step(
        self,
        env_state: EnvironmentState,
        *,
        random_key: PRNGKeyArray,
        dt: float,
        **kwargs: Any,
    ) -> BaseScriptState:
        """
        Computes the next state of a script for a single time step.

        This is a singledispatch function that delegates to a specific
        implementation based on the concrete type of the `script` object. It
        encapsulates the core logic of the pedestrian's behavior.

        Args:
            script: The script object containing static configuration.
            env_state: The current state of the main environment.
            env_config: The configuration of the main environment.
            random_key: A JAX PRNG key for any stochastic operations.

        Returns:
            The updated script state for the next time step.
        """
        # Default behavior: If no specific script is matched, the pedestrian remains static.
        raise NotImplementedError(f"No script matched for script type: {type(self)}.")
