"""Defines the abstract interface for a policy evaluator.

This module, part of the `blueprints` layer, establishes the foundational
contract for a policy evaluator component. A policy evaluator is responsible for
calculating the "value" or "desirability" of different action sequences
(policies) from the perspective of the agent's goals.

In active inference, this value is typically the Expected Free Energy (EFE),
which balances the agent's desire to achieve its preferred outcomes (pragmatic
value) with its drive to gather information and reduce uncertainty about the
world (epistemic value).

This module provides the base abstract classes for:
1.  `Preference`: Defines the agent's goals or desired observations.
2.  `PolicyEvaluatorConfig`: The static configuration for an evaluator.
3.  `PolicyEvaluator`: The evaluator itself, which computes a score for a policy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Any
from functools import partial

from jaxtyping import PRNGKeyArray
from flax.struct import dataclass

from cogni_drive.core.common import Scalar
from cogni_drive.interfaces.action import Policy
from cogni_drive.interfaces.agent import AgentState


@dataclass
class Preference:
    """Defines an agent's preferences or goals.

    This dataclass serves as a container for the agent's desired outcomes. In the
    context of active inference, this typically specifies a target distribution
    over future observations. The policy evaluator uses these preferences to
    calculate the pragmatic value of a policy, which quantifies how likely a
    policy is to lead to these desired states.

    Concrete implementations should subclass this to define the specific
    structure of their preferences.
    """


@dataclass
class PolicyEvaluator(ABC):
    """An abstract base class for a policy evaluator.

    This class defines the interface for policy evaluation as a pure, stateless
    function namespace. Its primary responsibility is to provide an `evaluate`
    method that takes a policy, an initial state, and an agent's preferences,
    then returns a scalar value representing the policy's desirability (e.g.,
    negative Expected Free Energy).

    The evaluation process typically involves simulating the policy's execution
    using a world model to predict future states and observations, and then
    scoring those outcomes against the agent's preferences.
    """

    @abstractmethod
    def evaluate(
        self,
        random_key: PRNGKeyArray,
        init_state: AgentState,
        policy: Policy,
        *,
        preference: Preference | None = None,
        **kwargs: Any,
    ) -> Scalar:
        """Evaluates a given policy from a starting state.

        This method calculates a scalar score for a policy. In the context of
        planning as inference, this score is typically the negative Expected
        Free Energy, which the planner will seek to minimize.

        Args:
            random_key: A JAX PRNG key for any stochastic processes during the
                policy rollout and evaluation.
            init_state: The initial `AgentState` (e.g., `Belief`) from which
                the policy rollout will be simulated.
            policy: The sequence of actions to be evaluated.
            cfg: The optional static configuration for the policy evaluator.
            preference: An optional object defining the agent's goals, against
                which the policy is scored.
            **kwargs: Additional keyword arguments that may be required by
                specific `PolicyEvaluator` subclasses. For example, some
                evaluators may require a `world_model_cfg`.

        Returns:
            A scalar value representing the cost or negative utility of the
            policy. Lower values are generally better.
        """
        raise NotImplementedError

    def evaluate_fn(
        self,
        *,
        preference: Preference | None = None,
        **kwargs: Any,
    ) -> Callable[[PRNGKeyArray, AgentState, Policy], Scalar]:
        """Creates a policy evaluation function with a fixed configuration.

        This class method acts as a factory. It takes the static components of
        the evaluation (the configuration, preferences, and any other keyword
        arguments) and returns a new function that conforms to the signature
        required by planners. The returned function's signature is:
        `evaluate(random_key, initial_state, policy) -> score`.

        Args:
            preference: An object defining the agent's goals.
            **kwargs: Additional keyword arguments to be pre-applied to the
                `evaluate` method.

        Returns:
            A callable that takes a PRNG key, an initial state, and a policy,
            and returns a scalar score.
        """
        return partial(self.evaluate, preference=preference, **kwargs)
