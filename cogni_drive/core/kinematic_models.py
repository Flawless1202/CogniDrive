"""Implements common, pure kinematic models for state propagation.

This module provides stateless, JAX-based functions that describe how the
kinematic state of an object evolves over time given certain inputs. These models
are fundamental, domain-agnostic physics calculations and belong to the `core`
layer of the architecture. They operate exclusively on physical data types
(e.g., state, acceleration) defined in `core.common`.
"""

from __future__ import annotations

from cogni_drive.core.common import Acceleration2D, KinematicState2D


def pointmass_kinematic_model(
    state: KinematicState2D,
    acceleration: Acceleration2D,
    dt: float,
) -> KinematicState2D:
    """Propagates a 2D point mass forward in time using a kinematic model.

    This function applies the standard equations of motion for an object under
    constant acceleration over a discrete time interval `dt`. It's a fundamental
    model for predicting the future state of an object when its acceleration is
    assumed to be constant during the timestep.

    The equations used are:
        v_new = v_old + a * dt
        p_new = p_old + v_old * dt + 0.5 * a * dt^2

    Args:
        state: The current kinematic state (`p_old`, `v_old`) of the point mass.
        acceleration: The constant acceleration `a` assumed to be applied over
            the entire duration of the time step.
        dt: The time step duration in seconds over which to propagate the state.

    Returns:
        The next kinematic state (`p_new`, `v_new`) of the point mass after `dt`.
    """
    pos = state.position
    vel = state.velocity

    new_vel = vel + acceleration * dt
    new_pos = pos + vel * dt + 0.5 * acceleration * dt**2

    return KinematicState2D(
        position=new_pos,
        velocity=new_vel,
        acceleration=acceleration,
    )
