"""Provides utility functions for planner implementations.

This module, part of the `blueprints` layer, contains reusable helper functions
that are commonly used by various planner implementations, particularly those
that are sampling-based.
"""

from __future__ import annotations

from jaxtyping import ArrayLike, Float, PRNGKeyArray
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.stats import norm
import tensorflow_probability.substrates.jax as tfp

from cogni_drive.interfaces.action import Policy


def sample_policy_gaussian(
    key: PRNGKeyArray,
    num_samples: int,
    mean: Float[ArrayLike, "horizon dim"],
    log_std: Float[ArrayLike, "horizon dim"],
) -> Policy:
    """Samples a batch of policies from a diagonal Gaussian distribution.

    This function uses the reparameterization trick to sample policies. It first
    draws samples from a standard normal distribution and then scales and shifts
    them using the provided mean and standard deviation. This technique allows
    gradients to flow through the sampling process, which is essential for certain
    optimization algorithms.

    Args:
        key: The JAX PRNG key to use for sampling.
        num_samples: The number of policy samples to generate in the batch.
        mean: The mean of the Gaussian distribution for each action in the
            policy. Shape: `(horizon, dim)`.
        log_std: The natural logarithm of the standard deviation for each action
            in the policy. Using log-space for standard deviation is a common
            practice to ensure the standard deviation remains positive.
            Shape: `(horizon, dim)`.

    Returns:
        A batch of sampled policies with shape `(num_samples, horizon, dim)`.
    """
    horizon, dim = mean.shape
    # Sample from a standard normal distribution (mean=0, std=1).
    epsilon = jr.normal(key, (num_samples, horizon, dim))

    # Scale and shift the standard normal samples to match the desired distribution.
    # This is the reparameterization trick: sample = mean + std * epsilon.
    # We use None to expand dims for broadcasting: (H, D) -> (1, H, D).
    std = jnp.exp(log_std)
    sampled_policies = mean[None, :, :] + epsilon * std[None, :, :]
    return sampled_policies


def sample_policy_qmc(
    key: PRNGKeyArray,
    num_samples: int,
    mean: Float[ArrayLike, "horizon dim"],
    log_std: Float[ArrayLike, "horizon dim"],
) -> Policy:
    """Samples a batch of policies using Quasi-Monte Carlo (QMC) methods.

    This function generates samples from a target Gaussian distribution by first
    creating a low-discrepancy sequence (Halton sequence) and then transforming
    it using the inverse cumulative distribution function (CDF) of the target
    Gaussian. QMC samples tend to cover the sample space more evenly than
    standard pseudo-random samples, often leading to more accurate estimates
    in sampling-based methods for the same number of samples.

    Args:
        key: The JAX PRNG key to use for sampling.
        num_samples: The number of policy samples to generate in the batch.
        mean: The mean of the target Gaussian distribution.
            Shape: `(horizon, dim)`.
        log_std: The natural logarithm of the standard deviation of the target
            distribution. Shape: `(horizon, dim)`.

    Returns:
        A batch of sampled policies with shape `(num_samples, horizon, dim)`.
    """
    horizon, dim = mean.shape

    def sample_policy_qmc_body(key: PRNGKeyArray) -> Policy:
        """Generates a single policy sample using a Halton sequence."""
        # Generate a low-discrepancy sequence uniformly distributed in [0, 1].
        # Each point in the sequence is a `dim`-dimensional vector.
        uniform_samples = tfp.mcmc.sample_halton_sequence(
            dim=dim, num_results=horizon, seed=key
        )
        # Transform the uniform samples to follow the target Gaussian distribution
        # using the inverse CDF (also known as the percent point function, ppf).
        std = jnp.exp(log_std)
        return norm.ppf(uniform_samples, loc=mean, scale=std)

    # Use vmap to efficiently generate a batch of `num_samples` policies,
    # providing a different key for each sample to ensure independent sequences.
    gaussian_samples = jax.vmap(sample_policy_qmc_body, in_axes=0)(
        jr.split(key, num_samples)
    )

    return gaussian_samples
