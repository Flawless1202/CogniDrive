"""Implements a policy evaluator based on Expected Free Energy (EFE).

This module provides a concrete implementation of a `PolicyEvaluator` that
computes the Expected Free Energy (EFE) for a given policy. It leverages a
`WorldModel` to perform rollouts, simulating the agent's future belief
evolution and predicting observations.

The core logic is encapsulated in the `WorldModelEFEPolicyEvaluator` class,
which uses `jax.lax.scan` for efficient, JIT-compatible trajectory simulation.
It follows the template method pattern, requiring subclasses to implement the
specific single-step pragmatic and epistemic value calculations.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
from flax.struct import dataclass
from jaxtyping import PRNGKeyArray

from cogni_drive.core.common import Scalar
from cogni_drive.interfaces.action import Action, Policy
from cogni_drive.blueprints.evaluators.base import PolicyEvaluator, Preference
from cogni_drive.blueprints.wms.base import Belief, PredictedObservation, WorldModel


@dataclass
class WorldModelEFEPolicyEvaluator(PolicyEvaluator):
    """Evaluates policies by computing EFE using a world model rollout.

    This class provides a generic framework for calculating the Expected Free
    Energy. It simulates a policy's execution step-by-step using a world model,
    accumulating the pragmatic and epistemic values at each step. The specific
    world model used for the rollout is determined by the concrete subclass
    implementing the `world_model` abstract method.

    The final score is the discounted sum of these values, representing the
    negative EFE, which a planner should aim to minimize.

    This class is abstract and requires concrete implementations for calculating
    the single-step pragmatic and epistemic values, which are task-dependent.
    """

    discount_factor: float
    epistemic_weight: float

    def evaluate(
        self,
        random_key: PRNGKeyArray,
        init_state: Belief,
        policy: Policy,
        *,
        preference: Preference,
        world_model: WorldModel,
    ) -> Scalar:
        """Rolls out a policy to compute its total negative Expected Free Energy.

        This function simulates the consequences of a policy (a sequence of
        actions) starting from an initial belief. It uses `jax.lax.scan` for an
        efficient rollout over the policy's time horizon. During the rollout,
        it accumulates the predicted pragmatic and epistemic values.

        The total value is the discounted sum of these components, weighted and
        combined to represent the negative EFE. A planner's goal is to find a
        policy that minimizes this value.

        Args:
            random_key: A JAX PRNG key for any stochastic processes in the
                simulation (e.g., in the world model's transition or
                observation models).
            init_state: The initial belief state to start the rollout from.
            policy: A sequence of actions to be evaluated.
            preference: An object defining the agent's goals, against which the
                policy is scored.
            world_model: The world model used during the rollout.

        Returns:
            A scalar representing the total negative EFE of the policy.
        """

        def _scan_step_fn(carry: Tuple[PRNGKeyArray, Belief], action: Action):
            """Represents a single step of the rollout simulation."""
            key_iter, current_belief = carry
            key_transition, key_observation, key_iter = jr.split(key_iter, 3)

            # 1. Propagate belief to the next step using the transition model.
            next_belief = world_model.hypothesis_transition_model(
                key_transition, current_belief, action
            )

            # 2. Predict the observation from the propagated belief state.
            observation = world_model.observation_model(key_observation, next_belief)

            # 3. Calculate the pragmatic value for this step.
            pragmatic_value = self.calculate_pragmatic_value_single_step(
                observation, action, preference=preference
            )

            # 4. Calculate the epistemic value for this step.
            epistemic_value = self.calculate_epistemic_value_single_step(observation)

            return (key_iter, next_belief), (pragmatic_value, epistemic_value)

        # jax.lax.scan efficiently unrolls the loop over the policy horizon.
        _, (pragmatic_values_horizon, epistemic_values_horizon) = jax.lax.scan(
            _scan_step_fn, (random_key, init_state), policy
        )

        # Create a discount factor array (e.g., [1, 0.99, 0.9801, ...]).
        horizon_length = policy.shape[0]
        discounts = self.discount_factor ** jnp.arange(horizon_length)

        # Calculate the total discounted value. Minimizing this value is
        # equivalent to maximizing the EFE.
        total_pragmatic_value = jnp.sum(discounts * pragmatic_values_horizon)
        total_epistemic_value = jnp.sum(discounts * epistemic_values_horizon)

        return -total_pragmatic_value - self.epistemic_weight * total_epistemic_value

    @abstractmethod
    def calculate_pragmatic_value_single_step(
        self,
        observation: PredictedObservation,
        action: Action,
        *,
        preference: Preference | None = None,
    ) -> Scalar:
        """Calculates the pragmatic value for a single planning step.

        The pragmatic value (or extrinsic value) quantifies how much a predicted
        observation aligns with the agent's preferences. It reflects the
        expected utility of reaching a particular state.

        Args:
            observation: The predicted observation from the world model.
            action: The action taken at this step of the policy.
            cfg: The configuration for the policy evaluator.
            preference: An object defining the agent's goals.

        Returns:
            A scalar representing the pragmatic value for the step.
        """
        raise NotImplementedError

    @abstractmethod
    def calculate_epistemic_value_single_step(
        self, observation: PredictedObservation
    ) -> Scalar:
        """Calculates the epistemic value for a single planning step.

        The epistemic value (or intrinsic value) quantifies the information gain
        expected from a predicted observation. It drives the agent to reduce
        uncertainty about its environment and internal models.

        Args:
            observation: The predicted observation from the world model.
            cfg: The configuration for the policy evaluator.

        Returns:
            A scalar representing the epistemic value for the step.
        """
        raise NotImplementedError
