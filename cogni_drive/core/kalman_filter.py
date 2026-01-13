"""A JAX implementation of a standard Kalman filter."""

from __future__ import annotations

from typing import Tuple, Union

import jax.numpy as jnp
from flax.struct import dataclass
from jax.scipy.linalg import solve
from jax.scipy.stats import multivariate_normal
from jaxtyping import ArrayLike, Float

from cogni_drive.core.common import KinematicState2D

Matrix6x6 = Union[Float[ArrayLike, "6 6"], Float[ArrayLike, "N 6 6"]]


@dataclass
class KalmanFilterParams:
    """Stores the parameters for a linear time-invariant Kalman Filter.

    The matrices define a linear dynamical system of the form:
        x_k = F * x_{k-1} + B * u_{k-1} + w_k  (state equation)
        z_k = H * x_k + v_k                     (measurement equation)

    where w_k is the process noise (covariance Q) and v_k is the measurement
    noise (covariance R). N is the state dimension and M is the measurement
    dimension.

    Attributes:
        F: State transition matrix [N, N], relates the state at the previous
            time step to the state at the current time step.
        H: Observation matrix [M, N], relates the state to the measurement.
        Q: Process noise covariance matrix [N, N], representing the uncertainty
            in the process model.
        R: Observation noise covariance matrix [M, M], representing the
            uncertainty in the measurement.
        B: Control-input matrix [N, M], relates the control input to the state.
    """

    F: Float[ArrayLike, "N N"]
    H: Float[ArrayLike, "M N"]
    Q: Float[ArrayLike, "N N"]
    R: Float[ArrayLike, "M M"]
    B: Float[ArrayLike, "N M"]


@dataclass
class BeliefState2D(KinematicState2D):
    """Represents a probabilistic belief over a 2D kinematic state.

    This extends the deterministic `KinematicState2D` with a covariance matrix,
    fully characterizing a Gaussian distribution over the state space
    `[px, py, vx, vy, ax, ay]`.

    Attributes:
        covariance: The 6x6 state error covariance matrix (P), which quantifies
            the uncertainty of the state estimate.
    """

    covariance: Matrix6x6

    @property
    def kinematics(self) -> KinematicState2D:
        """Returns the kinematic state of the belief state."""
        return KinematicState2D(
            position=self.position,
            velocity=self.velocity,
            acceleration=self.acceleration,
        )


class KalmanFilter:
    """A collection of static methods to implement a Kalman filter.

    This class provides a stateless, functional implementation of a Kalman filter,
    suitable for use with JAX. All filter operations (predict, update) are
    class methods that take the current state and parameters as input and
    return a new state, without modifying any internal state.
    """

    @classmethod
    def create_constant_acceleration_params(
        cls, sigma_a: float, sigma_z: float, dt: float
    ) -> KalmanFilterParams:
        """Creates Kalman filter parameters for a 2D constant acceleration model.

        This model assumes the state is `[px, py, vx, vy, ax, ay]` and the
        control input `u` is jerk `[jx, jy]` (the rate of change of
        acceleration). The process noise is modeled as continuous white noise
        in acceleration (equivalent to a random walk in acceleration), which is
        integrated over the time step `dt` to get the discrete process noise
        covariance Q. Observations are assumed to be of the position `[px, py]`
        only.

        Args:
            sigma_a: The standard deviation of the process noise (modeled in the
                acceleration space).
            sigma_z: The standard deviation of the observation noise (position).
            dt: The time step duration.

        Returns:
            An instance of KalmanFilterParams configured for the constant
            acceleration model.
        """
        F = jnp.array(
            [
                [1.0, 0.0, dt, 0, 0.5 * dt**2, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0, 0.5 * dt**2],
                [0.0, 0.0, 1.0, 0.0, dt, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ]
        )
        H = jnp.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
            ]
        )
        # Q is derived from integrating continuous white noise acceleration
        Q_base = jnp.array(
            [
                [dt**4 / 4, 0.0, dt**3 / 2, 0.0, dt**2 / 2, 0.0],
                [0.0, dt**4 / 4, 0.0, dt**3 / 2, 0.0, dt**2 / 2],
                [dt**3 / 2, 0.0, dt**2, 0.0, dt, 0.0],
                [0.0, dt**3 / 2, 0.0, dt**2, 0.0, dt],
                [dt**2 / 2, 0.0, dt, 0.0, 1.0, 0.0],
                [0.0, dt**2 / 2, 0.0, dt, 0.0, 1.0],
            ]
        )
        Q = sigma_a**2 * Q_base
        R = jnp.eye(2) * sigma_z**2
        B = jnp.array(
            [
                [dt**2 / 2, 0],
                [0, dt**2 / 2],
                [dt, 0],
                [0, dt],
                [1, 0],
                [0, 1],
            ]
        )
        return KalmanFilterParams(F, H, Q, R, B)

    @classmethod
    def predict(
        cls,
        state: BeliefState2D,
        params: KalmanFilterParams,
        u: Float[ArrayLike, "M"] = jnp.array([0, 0]),
    ) -> BeliefState2D:
        """Performs the prediction step of the Kalman filter.

        This step projects the state and covariance estimates forward in time based
        on the system's dynamics model.
        - State prediction: `x_pred = F * x_hat + B * u`
        - Covariance prediction: `P_pred = F * P_hat * F^T + Q`

        Args:
            state: The current belief state (x_hat, P_hat) at time t-1.
            params: The Kalman filter parameters.
            u: The control vector (e.g., jerk) at time t-1. Defaults to a
                zero vector. The dimension of u is assumed to be M (the
                measurement dimension).

        Returns:
            The predicted belief state for time t.
        """
        x_hat, P_hat = cls._get_state_and_covariance(state)
        x_pred = params.F @ x_hat + params.B @ u
        P_pred = params.F @ P_hat @ params.F.T + params.Q

        # Clip covariance to prevent numerical instability from large values
        P_pred = jnp.clip(P_pred, max=1e6)

        return state.replace(
            position=x_pred[:2],
            velocity=x_pred[2:4],
            acceleration=x_pred[4:],
            covariance=P_pred,
        )

    @classmethod
    def update(
        cls,
        state: BeliefState2D,
        z: Float[ArrayLike, "M"],
        params: KalmanFilterParams,
    ) -> BeliefState2D:
        """Performs the update step of the Kalman filter.

        This step corrects, or updates, the predicted state using the current
        measurement `z`. It computes the Kalman gain and then updates the state
        estimate and its covariance.

        This implementation uses the Joseph form for the covariance update, which
        is more numerically stable than the standard form, ensuring that the
        covariance matrix remains positive semi-definite.

        Args:
            state: The predicted belief state from the predict step.
            z: The current observation (measurement).
            params: The Kalman filter parameters.

        Returns:
            The updated (posterior) belief state after incorporating the measurement.
        """
        x_pred, P_pred = cls._get_state_and_covariance(state)

        # Innovation (measurement residual)
        y = z - params.H @ x_pred

        # Innovation covariance
        S = params.H @ P_pred @ params.H.T + params.R

        # Optimal Kalman gain
        # K = P_pred @ H.T @ inv(S) is computed via solve() for numerical stability
        K = solve(S, params.H @ P_pred, assume_a="pos").T

        # Updated (a posteriori) state estimate
        x_new = x_pred + K @ y

        # Updated (a posteriori) state covariance using Joseph form for stability:
        # P_new = (I - K @ H) @ P_pred @ (I - K @ H).T + K @ R @ K.T
        I = jnp.eye(P_pred.shape[0])
        I_minus_KH = I - K @ params.H
        P_new = I_minus_KH @ P_pred @ I_minus_KH.T + K @ params.R @ K.T

        return state.replace(
            position=x_new[:2],
            velocity=x_new[2:4],
            acceleration=x_new[4:],
            covariance=P_new,
        )

    @classmethod
    def log_likelihood(
        cls,
        state: BeliefState2D,
        z: Float[ArrayLike, "M"],
        params: KalmanFilterParams,
    ) -> Float[ArrayLike, ""]:
        """Calculates the log-likelihood of an observation given the predicted state.

        This computes the log of the probability density `p(z | x_pred)`, which
        follows a Gaussian distribution. The mean of this distribution is the
        predicted observation `H * x_pred`, and its covariance is the innovation
        covariance `H * P_pred * H^T + R`.

        This value is often used as a weight or importance factor in more
        advanced filters, such as in a particle filter, to score how well a
        given prediction matches the actual measurement.

        Args:
            state: The predicted belief state against which to evaluate the
                observation.
            z: The current observation.
            params: The Kalman filter parameters.

        Returns:
            The scalar log-likelihood of the observation.
        """
        x_pred, P_pred = cls._get_state_and_covariance(state)

        # The observation is predicted to be a Gaussian distribution
        z_pred_mean = params.H @ x_pred
        z_pred_cov = params.H @ P_pred @ params.H.T + params.R

        return multivariate_normal.logpdf(
            z.flatten(), mean=z_pred_mean.flatten(), cov=z_pred_cov
        )

    @classmethod
    def _get_state_and_covariance(
        cls,
        state: BeliefState2D,
    ) -> Tuple[Float[ArrayLike, "N"], Float[ArrayLike, "N N"]]:
        """A private helper to unpack the state vector and covariance matrix.

        This function converts the structured `BeliefState2D` object into the flat
        state vector `x = [px, py, vx, vy, ax, ay]` and the covariance matrix `P`
        as used in the standard Kalman filter equations. The use of `axis=-1`
        makes it robust to batched inputs where the batch dimension is the
        first axis.

        Args:
            state: The BeliefState2D object.

        Returns:
            A tuple containing:
                - The flattened state vector.
                - The 6x6 covariance matrix.
        """
        return (
            jnp.concatenate(
                [state.position, state.velocity, state.acceleration], axis=-1
            ),
            state.covariance,
        )
