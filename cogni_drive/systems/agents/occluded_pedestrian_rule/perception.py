"""Implements the perception model for the Occluded Pedestrian agent system.

This module provides a concrete implementation of the perception blueprint for
the specific task of the occluded pedestrian environment. It defines the exact
structure of the `Observation` for this system and implements the logic for
transforming a `Sensation` into this structured `Observation`.
"""

from __future__ import annotations

from flax.struct import dataclass

from cogni_drive.core.common import BooleanFlag, KinematicState2D, Position2D
from cogni_drive.core.geometry import Polygon
from cogni_drive.blueprints.perceptions.base import (
    Observation as BaseObservation,
    PerceptionModel as BasePerceptionModel,
)
from cogni_drive.systems.environments.occluded_pedestrian import Sensation


@dataclass
class Observation(BaseObservation):
    """A structured observation in the occluded pedestrian environment.

    This dataclass represents the world state as perceived by the agent after
    processing a raw `Sensation`. It contains all the high-level information
    the world model needs to update its belief.

    Attributes:
        ego_kinematics: The kinematic state (position, velocity, etc.) of the
            ego vehicle.
        pedestrian_position: The 2D position of the pedestrian.
        occluder_shape: The polygonal shape of the occluding object.
        pedestrian_visible: A flag indicating whether the pedestrian is
            currently visible to the ego vehicle.
        conflict_status: A flag indicating whether the ego vehicle and the
            pedestrian are currently in a collision state.
    """

    ego_kinematics: KinematicState2D
    pedestrian_position: Position2D
    occluder_shape: Polygon
    pedestrian_visible: BooleanFlag
    conflict_status: BooleanFlag


@dataclass
class PerceptionModel(BasePerceptionModel):
    """A perception model for the occluded pedestrian environment.

    This perception model serves as a direct transformation layer. In this
    simulated environment, the `Sensation` already contains structured, high-level
    information. This model's `perceive` method therefore performs a simple
    pass-through, converting the `Sensation` dataclass into the `Observation`
    dataclass required by the agent's world model.
    """

    def perceive(self, sensation: Sensation) -> Observation:
        """Transforms a Sensation from the environment into a structured Observation.

        In this simulated context, the Sensation already contains high-level
        structured data. This method therefore performs a direct translation
        from the Sensation dataclass to the Observation dataclass.

        Args:
            sensation: The raw sensation data from the environment.
            cfg: The perception model configuration (unused in this
                implementation, included for interface compatibility).

        Returns:
            A structured `Observation` object containing the perceived state.
        """
        return Observation(
            ego_kinematics=sensation.ego_kinematics,
            pedestrian_position=sensation.pedestrian_position,
            occluder_shape=sensation.occluder_shape,
            pedestrian_visible=sensation.pedestrian_visible,
            conflict_status=sensation.conflict_status,
        )
