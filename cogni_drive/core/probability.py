"""Provides fundamental, reusable probability density functions (PDFs).

This module contains pure, JAX-based functions for calculating the log-probability
densities of various statistical distributions. These are foundational utilities
that belong to the `core` layer and can be used by any higher-level module that
needs to perform probabilistic calculations (e.g., world models, evaluators).

Working in log-space is a common practice in machine learning and robotics to
improve numerical stability by avoiding underflow when multiplying many small
probabilities.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import ArrayLike
from jax.scipy.stats.norm import logpdf


def log_gaussian_pdf(x: ArrayLike, mu: ArrayLike, sigma: ArrayLike) -> ArrayLike:
    """Computes the log of the Gaussian (Normal) probability density function.

    This function serves as a wrapper around `jax.scipy.stats.norm.logpdf` to
    provide a consistent interface within the project's `core` layer.

    Args:
        x: The point(s) at which to evaluate the log-PDF.
        mu: The mean (μ) of the Gaussian distribution.
        sigma: The standard deviation (σ) of the Gaussian distribution. Must be
            positive.

    Returns:
        The natural logarithm of the Gaussian probability density at `x`.
    """
    return logpdf(x, mu, sigma)


def log_triangular_pdf(x: ArrayLike, center: ArrayLike, width: ArrayLike) -> ArrayLike:
    """Computes the log of the symmetric triangular probability density function.

    The triangular distribution is a continuous probability distribution with a
    triangular shape. This implementation is for a symmetric triangle defined by
    its center and full width. The PDF is highest at the `center` and decreases
    linearly to zero at `center ± width / 2`.

    Args:
        x: The point(s) at which to evaluate the log-PDF.
        center: The center of the triangular distribution (the mode).
        width: The full width of the distribution's support (`base` of the
            triangle). Must be positive.

    Returns:
        The natural logarithm of the triangular probability density at `x`. For
        points outside the distribution's support (`|x - center| > width / 2`),
        a large negative number (representing log(0)) is returned.
    """
    half_width = width / 2.0
    # The PDF is max at (1/half_width) and zero at the edges.
    # The shape is (1 - |x-center|/half_width).
    # We add a small epsilon for numerical stability to avoid log(0).
    pdf_val = (1 - jnp.abs(x - center) / half_width) / half_width
    log_pdf = jnp.log(pdf_val + 1e-9)

    # For values outside the support, the probability is zero (log-prob is -inf).
    # We use a large negative number as a practical stand-in for -inf.
    is_in_support = jnp.abs(x - center) <= half_width
    return jnp.where(is_in_support, log_pdf, -1000.0)
