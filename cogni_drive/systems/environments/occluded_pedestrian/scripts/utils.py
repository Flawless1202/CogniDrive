from __future__ import annotations

from typing import Tuple

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PRNGKeyArray

from cogni_drive.core.common import Position2D
from cogni_drive.core.geometry import Box
from cogni_drive.systems.environments.occluded_pedestrian.common import (
    PedestrianScript,
)


def sample_from_range(key: PRNGKeyArray, value_range: Tuple[float, float]) -> float:
    """Samples a uniform value from a given min-max range."""
    min_val, max_val = value_range
    return jr.uniform(key, shape=(), minval=min_val, maxval=max_val)


def get_pedestrian_init_position(
    random_key: PRNGKeyArray, script_cfg: PedestrianScript, occluder_pos: Box
) -> Position2D:
    """
    Samples a random initial position for the pedestrian near the occluder.

    Args:
        random_key: A JAX PRNG key for sampling the position.
        script_cfg: The script configuration, used for geometry details.
        occluder_pos: The bounding box of the occluder.

    Returns:
        The sampled 2D initial position for the pedestrian.
    """
    _, y1, x2, y2 = occluder_pos

    x_offset = sample_from_range(random_key, script_cfg.pedestrian_x_offset)
    x_mean = x2 + x_offset
    y_mean = (y1 + y2) / 2.0
    # y_mean = y1 - 1.0
    x_std = x_offset / 3.0
    y_std = 1.0 / 6.0

    offset = jr.normal(random_key, (2,)) * jnp.array([x_std, y_std])
    pos = offset + jnp.array([x_mean, y_mean])

    return jnp.clip(
        pos,
        # min=jnp.array([x2, y2]),
        min=jnp.array([x2, y1 - 2.0]),
        max=jnp.array([x2 + script_cfg.pedestrian_x_offset[1] * 2, y1]),
    )
