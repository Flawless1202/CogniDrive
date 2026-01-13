"""Defines fundamental, domain-agnostic data structures and type aliases.

This module serves as the source of truth for the core data types used throughout
the application. It defines primitive physical quantities (e.g., position,
velocity), kinematic states, and common scalar types.

These definitions are intentionally kept pure and free from any higher-level
semantic meaning (such as "Action" or "Sensation"). They represent the foundational
mathematical and physical concepts upon which the rest of the architecture is
built. The `core` layer, including this file, should have no dependencies on
other layers like `interfaces` or `blueprints`.
"""

from __future__ import annotations

from typing import Union

import jax.numpy as jnp
from flax.struct import dataclass
from jaxtyping import ArrayLike, Bool, Float


#
# Primitive Type Aliases
#

BooleanFlag = Bool[ArrayLike, ""]
"""A scalar boolean flag, typically used for termination or status signals."""

Scalar = Float[ArrayLike, ""]
"""A scalar float value, often used for rewards, probabilities, or preferences."""

Position2D = Union[Float[ArrayLike, "2"], Float[ArrayLike, "N 2"]]
"""A 2D position vector `[x, y]` or a batch of `N` such vectors."""

Velocity2D = Union[Float[ArrayLike, "2"], Float[ArrayLike, "N 2"]]
"""A 2D velocity vector `[vx, vy]` or a batch of `N` such vectors."""

Acceleration2D = Union[Float[ArrayLike, "2"], Float[ArrayLike, "N 2"]]
"""A 2D acceleration vector `[ax, ay]` or a batch of `N` such vectors."""


#
# Kinematic State Dataclasses
#


@dataclass
class KinematicState:
    """A base dataclass for representing kinematic states.

    This class should be subclassed by more specific kinematic state definitions
    and should not be instantiated directly.
    """

    pass


@dataclass
class KinematicState2D(KinematicState):
    """Represents the kinematic state of a 2D point mass.

    This structure holds the complete kinematic information for an object
    moving in a 2D continuous space.

    Attributes:
        position: The 2D position vector `[x, y]`.
        velocity: The 2D velocity vector `[vx, vy]`.
        acceleration: The 2D acceleration vector `[ax, ay]`.
    """

    position: Position2D
    velocity: Velocity2D
    acceleration: Acceleration2D

    @property
    def heading(self) -> Scalar:
        """Computes the heading angle from the velocity vector.

        The heading represents the direction of motion.

        Returns:
            The heading angle in radians, defined in the interval `[-pi, pi]`.
        """
        return jnp.arctan2(self.velocity[1], self.velocity[0])

    def to_array(self) -> ArrayLike:
        """Converts the kinematic state to a JAX array.

        Returns:
            The kinematic state as a JAX array.
        """
        return jnp.concatenate(
            [self.position, self.velocity, self.acceleration], axis=-1
        )
