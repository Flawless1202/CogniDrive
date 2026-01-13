"""Provides reusable utility functions for policy evaluators.

This module contains helper functions for performing common calculations needed
in policy evaluation, particularly those related to information theory, such as
calculating entropy, which is fundamental for quantifying epistemic value.
"""

from jaxtyping import ArrayLike, Float
import jax.numpy as jnp


def H_Q_Binary(
    obs_batch: Float[ArrayLike, "N"], weights: Float[ArrayLike, "N"]
) -> Float[ArrayLike, ""]:
    """Calculates the Shannon entropy for a weighted binary random variable.

    This function computes the entropy of a categorical distribution over a
    binary outcome (0 or 1), where the probability of the outcomes is estimated
    from a set of weighted samples or particles.

    The probability of the outcome being '1' is calculated as the sum of the
    weights of all particles for which the outcome is '1'.

    Args:
        obs_batch: A batch of binary observations (0s or 1s) from N particles.
        weights: The corresponding weights for each particle. These weights
            MUST be normalized (i.e., sum to 1).

    Returns:
        The scalar Shannon entropy H(P) = -[p(0)log(p(0)) + p(1)log(p(1))].
    """
    # Calculate the empirical probability p(obs=1) by summing the weights of
    # particles where the observation is 1.
    p1 = jnp.clip(jnp.sum(obs_batch * weights), 0.0, 1.0)
    # The probability p(obs=0) is 1 - p1.
    p0 = jnp.clip(1.0 - p1, 0.0, 1.0)

    # Return the entropy: -p0*log(p0) - p1*log(p1).
    # An epsilon is added for numerical stability to avoid log(0).
    return -p0 * jnp.log(p0 + 1e-9) - p1 * jnp.log(p1 + 1e-9)
