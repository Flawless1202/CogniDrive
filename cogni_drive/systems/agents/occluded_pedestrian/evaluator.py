"""Implements the concrete policy evaluator for the Occluded Pedestrian task.

This module defines the agent's specific objectives by providing concrete
implementations for the pragmatic and epistemic value functions used by the
`WorldModelEFEPolicyEvaluator`. It translates the abstract goals of Active
Inference into tangible driving behaviors.

Key Implementations:
    - `Preference`: A dataclass specifying the agent's desired driving state
      (e.g., target speed, lane position) and control costs, forming the basis
      for the pragmatic value.
    - `PolicyEvaluator`: The main class that implements the following:
        - `calculate_pragmatic_value_single_step`: Defines the agent's preference
          for stable driving and collision avoidance.
        - `calculate_epistemic_value_single_step`: Defines the agent's drive to
          resolve uncertainty about the pedestrian's presence and visibility.
"""

from flax.struct import dataclass
import jax
import jax.numpy as jnp

from cogni_drive.core.common import Scalar
from cogni_drive.core.probability import log_gaussian_pdf
from cogni_drive.interfaces.action import CommandedAcceleration2D
from cogni_drive.blueprints.evaluators.base import Preference as BasePreference
from cogni_drive.blueprints.evaluators.utils import H_Q_Binary
from cogni_drive.blueprints.evaluators.wm_efe import (
    WorldModelEFEPolicyEvaluator as BasePolicyEvaluator,
)
from cogni_drive.systems.agents.occluded_pedestrian.wm import PredictedObservation

# A large negative value used as a penalty for predicted collisions.
_CONFLICT_PENALTY = -1e3


@dataclass
class Preference(BasePreference):
    """Defines the agent's driving preferences for the occluded pedestrian task.

    These parameters collectively define a Gaussian-like preference over the
    agent's state and control inputs. The evaluator uses these to calculate a
    log-probability score that encourages smooth driving (low acceleration),
    staying centered in the lane (y=0), and maintaining a target velocity.

    Attributes:
        y_mean: The desired mean for the ego vehicle's y-axis position.
        y_std: The standard deviation for the ego vehicle's y-axis position.
        vx_mean: The desired mean for the ego vehicle's x-axis velocity.
        vx_std: The standard deviation for the ego vehicle's x-axis velocity.
        vy_mean: The desired mean for the ego vehicle's y-axis velocity.
        vy_std: The standard deviation for the ego vehicle's y-axis velocity.
        ax_mean: The desired mean for the ego vehicle's x-axis acceleration.
        ax_std: The standard deviation for the ego vehicle's x-axis acceleration.
        ay_mean: The desired mean for the ego vehicle's y-axis acceleration.
        ay_std: The standard deviation for the ego vehicle's y-axis acceleration.
    """

    y_mean: float
    y_std: float
    vx_mean: float
    vx_std: float
    vy_mean: float
    vy_std: float
    ax_mean: float
    ax_std: float
    ay_mean: float
    ay_std: float


@dataclass
class PolicyEvaluator(BasePolicyEvaluator):
    """A policy evaluator for the Occluded Pedestrian task.

    This class provides the concrete implementations for the single-step
    pragmatic and epistemic value functions, defining the agent's specific
    objectives in this environment.
    """

    def calculate_pragmatic_value_single_step(
        self,
        observation: PredictedObservation,
        action: CommandedAcceleration2D,
        *,
        preference: Preference,
    ) -> Scalar:
        """Calculates the pragmatic value for a single step in the driving task.

        The pragmatic value is composed of two main parts:
        1.  **State and Control Preference**: A soft preference for maintaining a
            target state (e.g., lane position, velocity) and applying smooth
            controls (low acceleration), modeled as a log Gaussian probability.
        2.  **Expected Conflict Penalty**: A large negative penalty is applied
            if a collision is predicted. The final penalty is the expectation
            of this cost, calculated over the weighted particle belief.

        Args:
            observation: The predicted agent observation for the step.
            action: The action taken at this step of the policy.
            cfg: The configuration for the policy evaluator. Unused in this
                implementation but required by the interface.
            preference: The agent's driving preferences, defining the target
                state and control costs.

        Returns:
            A scalar representing the total pragmatic value for the step.
        """
        p = preference

        # Deconstruct state and action for clarity.
        ego_y = observation.ego_kinematics.position[1]
        ego_vx, ego_vy = observation.ego_kinematics.velocity
        ego_ax, ego_ay = action

        # Step 1: Calculate log-probability for ego state alignment and action cost.
        # This term encourages the agent to maintain a desired state while
        # penalizing large accelerations to encourage smooth driving.
        var = jnp.array([ego_y, ego_vx, ego_vy, ego_ax, ego_ay])
        mean = jnp.array([p.y_mean, p.vx_mean, p.vy_mean, p.ax_mean, p.ay_mean])
        std = jnp.array([p.y_std, p.vx_std, p.vy_std, p.ax_std, p.ay_std])
        log_p_state_control = jax.vmap(log_gaussian_pdf, in_axes=(0, 0, 0))(
            var, mean, std
        ).sum()

        # Step 2: Calculate the expected penalty for conflicts.
        # The expected penalty is the sum of the penalty weighted by the
        # probability (weight) of each particle that predicts a conflict.
        expected_conflict_penalty = jnp.sum(
            jnp.where(observation.particles.has_conflict, _CONFLICT_PENALTY, 0.0)
            * observation.particles.weights
        )

        return log_p_state_control + expected_conflict_penalty

    def calculate_epistemic_value_single_step(
        self, observation: PredictedObservation
    ) -> Scalar:
        """Calculates the epistemic value for a single step in the driving task.

        The epistemic value quantifies the expected information gain. Here, it
        is defined as the Shannon entropy of the belief about the pedestrian's
        visibility. Maximizing this value encourages the agent to take actions
        (e.g., moving forward) that resolve its uncertainty about whether a
        pedestrian is hidden behind the occluder.

        Args:
            observation: The predicted agent observation for the step.

        Returns:
            A scalar representing the epistemic value (information gain).
        """
        # The epistemic value is the entropy of the "pedestrian_is_visible"
        # variable, computed over the weighted particle distribution.
        return H_Q_Binary(
            observation.particles.pedestrian_is_visible,
            observation.particles.weights,
        )
