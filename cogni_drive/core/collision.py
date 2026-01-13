"""Provides algorithms for dynamic and static collision detection.

This module, part of the `core` architectural layer, builds upon the concepts
from `core.common` (kinematics) and `core.geometry` (shapes) to provide
high-level collision detection functionalities.

The central concept is the `Entity`, a data structure that combines a kinematic
state with a geometric model shape, representing a complete dynamic object.

The main functionalities include:
-   **Dynamic Collision Checking**: The primary function `do_entities_collide`
    checks for collisions between two moving entities over a future time
    interval.
-   **Algorithm Dispatching**: The collision checker intelligently selects the
    most appropriate algorithm. For simple, analytically solvable cases like
    circle-circle interactions, it uses a precise and efficient *continuous*
    collision detection method. For more complex shapes like polygons, it falls
    back to a robust *discrete time-stepping* approximation.
-   **Static Entity Creation**: A utility function `create_static_entity_from_shape`
    is provided to easily convert static geometric obstacles (e.g., walls
    defined in world coordinates) into the `Entity` format required by the
    collision engine.
"""

import jax
import jax.numpy as jnp
from flax.struct import dataclass

from cogni_drive.core.common import (
    KinematicState,
    KinematicState2D,
    BooleanFlag,
    Scalar,
)
from cogni_drive.core.geometry import (
    Shape,
    ModelShape,
    ModelCircle,
    rotate_and_translate,
    convert_to_model_shape,
    compute_center,
    do_shapes_overlap,
)

__all__ = ["Entity", "create_static_entity_from_shape", "do_entities_collide"]


@dataclass
class Entity:
    """Represents a dynamic object with both kinematic state and a physical shape.

    This is a central data structure that composes the "how it moves" (kinematics)
    and "what it is" (shape) aspects of an object in the simulation.

    Attributes:
        kinematics: The kinematic state of the object (position, velocity, etc.).
        model_shape: The `ModelShape` of the object, defined in a local,
            centered coordinate system. Using `model_shape` to avoid ambiguity
            with the `.shape` attribute of JAX arrays.
    """

    kinematics: KinematicState
    model_shape: ModelShape


def create_static_entity_from_shape(shape: Shape) -> Entity:
    """Creates a static Entity from a shape defined in the world frame.

    This utility function is a bridge between defining an object geometrically in
    the world (e.g., a wall as a Polygon with arbitrary vertices) and representing
    it as a standard Entity for use in the physics and collision engine.

    The created entity will have zero velocity and acceleration.

    Args:
        shape: A `Shape` instance (e.g., `Polygon`, `Circle`) with its
            properties defined in world coordinates.

    Returns:
        An `Entity` instance representing the static object.
    """
    # 1. Convert the world-space shape into a centered, model-space shape.
    model_shape = convert_to_model_shape(shape)

    # 2. Extract the position (center) from the original world-space shape.
    world_position = compute_center(shape)

    # 3. Create a static kinematic state at that world position.
    static_kinematics = KinematicState2D(
        position=world_position,
        velocity=jnp.zeros(2),
        acceleration=jnp.zeros(2),
    )

    return Entity(kinematics=static_kinematics, model_shape=model_shape)


def do_entities_collide(entity1: Entity, entity2: Entity, dt: float) -> BooleanFlag:
    """Checks for collision between two dynamic entities over a PAST time interval.

    This function determines if a collision occurred between t=-dt and t=0,
    leading up to the current state of the entities.

    It works by "reversing time": it calculates the states of the entities at
    t=-dt and then uses the forward-looking collision checker to see if a
    collision would have occurred to bring them to their current state.

    Args:
        entity1: The first dynamic entity in its current state (at t=0).
        entity2: The second dynamic entity in its current state (at t=0).
        dt: The time interval (in seconds) in the past over which to check.

    Returns:
        True if a collision is predicted to have occurred, False otherwise.
    """

    def _get_past_kinematics(kin: KinematicState2D, dt: float) -> KinematicState2D:
        """Calculates the kinematic state at time t=-dt, assuming constant acceleration."""
        # This is the inverse of the pointmass_kinematic_model equations.
        # v_current = v_past + a * dt  =>  v_past = v_current - a * dt
        # p_current = p_past + v_past * dt + 0.5 * a * dt^2
        #  => p_past = p_current - v_current * dt + 0.5 * a * dt^2
        accel = kin.acceleration
        vel = kin.velocity
        pos = kin.position

        past_velocity = vel - accel * dt
        past_position = pos - vel * dt + 0.5 * accel * dt**2

        # The acceleration is assumed to be constant over the interval.
        return kin.replace(position=past_position, velocity=past_velocity)

    # Create entities representing the state at t=-dt
    past_entity1 = entity1.replace(
        kinematics=_get_past_kinematics(entity1.kinematics, dt)
    )
    past_entity2 = entity2.replace(
        kinematics=_get_past_kinematics(entity2.kinematics, dt)
    )

    # Check for a "future" collision from the past state to the current state.
    return do_entities_collide_in_future(past_entity1, past_entity2, dt)


def do_entities_collide_in_future(
    entity1: Entity, entity2: Entity, dt: float
) -> BooleanFlag:
    """Checks for collision between two dynamic entities over a time interval.

    This function serves as the main entry point for collision detection. It
    intelligently dispatches to the most appropriate algorithm based on the
    shapes of the entities.

    - For `Circle` vs `Circle` collisions, it uses a precise, continuous
      method that solves for the exact time of impact.
    - For any collision involving a `Polygon` or `Rectangle`, it uses a
      discrete time-stepping approach that checks for overlaps at several
      points within the time interval.

    To represent a static obstacle, create an `Entity` with a `Kinematics`
    model where velocity and acceleration are zero, for example by using the
    `create_static_entity_from_shape` factory function.

    Args:
        entity1: The first dynamic entity.
        entity2: The second dynamic entity.
        dt: The time interval (in seconds) over which to check for collisions.

    Returns:
        True if a collision is predicted to occur, False otherwise.
    """
    shape1 = entity1.model_shape
    shape2 = entity2.model_shape

    # For two circles, we can use a precise and efficient continuous check.
    is_circle_vs_circle = isinstance(shape1, ModelCircle) & isinstance(
        shape2, ModelCircle
    )

    if is_circle_vs_circle:
        return _do_continuous_dynamic_circles_collide(entity1, entity2, dt)
    else:
        return _do_discrete_time_collision_check(entity1, entity2, dt)


def _do_continuous_dynamic_circles_collide(
    entity1: Entity, entity2: Entity, dt: float
) -> BooleanFlag:
    """Performs precise continuous collision detection for two moving circles.

    This function determines if two entities, modeled as circles moving at a
    constant velocity, will collide within a given time interval [0, dt]. It
    solves a quadratic equation to find the exact time of impact.

    Args:
        entity1: The first entity, which must have a `ModelCircle` shape.
        entity2: The second entity, which must have a `ModelCircle` shape.
        dt: The time interval (in seconds) over which to check for collisions.

    Returns:
        True if a collision is predicted, False otherwise.
    """
    kin1: KinematicState2D = entity1.kinematics
    kin2: KinematicState2D = entity2.kinematics
    shape1: ModelCircle = entity1.model_shape
    shape2: ModelCircle = entity2.model_shape
    threshold = shape1.radius + shape2.radius

    # Relative kinematics
    p_rel = kin1.position - kin2.position
    v_rel = kin1.velocity - kin2.velocity

    # Quadratic equation coefficients for distance-squared check:
    # ||p_rel + v_rel*t||^2 = threshold^2
    a = jnp.dot(v_rel, v_rel)
    b = 2 * jnp.dot(p_rel, v_rel)
    c = jnp.dot(p_rel, p_rel) - threshold**2

    # Case 1: Objects are already overlapping at t=0.
    is_initial_overlap = c <= 0.0

    # Case 2: Objects might collide in the future.
    # A collision can only happen if they are moving towards each other (b < 0)
    # and the quadratic equation has real roots (discriminant >= 0).
    discriminant = b**2 - 4 * a * c
    is_approaching = b < 0.0
    has_real_roots = discriminant >= 0.0

    # Find the first time of impact (the smaller root of the quadratic eq).
    # Add a small epsilon to `a` to prevent division by zero.
    sqrt_discriminant = jnp.sqrt(jnp.maximum(0.0, discriminant))
    time_of_impact = (-b - sqrt_discriminant) / jnp.maximum(2 * a, 1e-9)

    # A valid future collision occurs if the conditions are met AND
    # the time of impact is within our time window [0, dt].
    is_future_collision = (
        is_approaching
        & has_real_roots
        & (time_of_impact >= 0.0)
        & (time_of_impact <= dt)
    )

    return is_initial_overlap | is_future_collision


def _do_discrete_time_collision_check(
    entity1: Entity, entity2: Entity, dt: float, num_steps: int = 3
) -> BooleanFlag:
    """Approximates collision detection by checking for overlaps at discrete time steps.

    This is a general-purpose checker for collisions involving polygons, where
    a precise continuous solution is complex.

    Args:
        entity1: The first dynamic entity.
        entity2: The second dynamic entity.
        dt: The total time interval to check.
        num_steps: The number of discrete steps to check within the interval.

    Returns:
        True if an overlap is found at any time step, False otherwise.
    """

    def _check_at_time(t: Scalar) -> BooleanFlag:
        """Checks for overlap at a single point in time `t`."""
        kin1: KinematicState2D = entity1.kinematics
        kin2: KinematicState2D = entity2.kinematics

        # Predict world shapes at time t
        world_shape1 = rotate_and_translate(
            shape=entity1.model_shape,
            angle=kin1.heading,
            translation=kin1.position + kin1.velocity * t,
        )
        world_shape2 = rotate_and_translate(
            shape=entity2.model_shape,
            angle=kin2.heading,
            translation=kin2.position + kin2.velocity * t,
        )
        return do_shapes_overlap(world_shape1, world_shape2)

    # Check at N points in time from 0 to dt. Using linspace with num_steps=1
    # will only check t=0. Using num_steps=2 checks start and end.
    time_points = jnp.linspace(0.0, dt, num_steps)
    any_collision = jax.vmap(_check_at_time)(time_points)
    return jnp.any(any_collision)
