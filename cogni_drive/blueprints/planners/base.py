"""Defines the most generic abstract interface for a planner.

This module, part of the `blueprints` layer, establishes the foundational
contract for any planner component. It defines the `Planner` abstract base
class, which is a JAX-compatible dataclass that holds its own configuration.

This base interface is intentionally kept minimal. Concrete planners can
implement the `plan` method based on their specific needs, utilizing the optional
`state` and `random_key` arguments as required. More specialized abstract
planners can be defined in other files by subclassing this base `Planner`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from flax.struct import dataclass
from jaxtyping import PRNGKeyArray

from cogni_drive.interfaces.action import Action
from cogni_drive.interfaces.agent import AgentState


@dataclass
class Planner(ABC):
    """An abstract base class for any planner.

    This class defines the interface for a planner as a pure, stateless
    function namespace.

    Its primary responsibility is to produce an action via the `plan` method.
    The `plan` method's output should only depend on its inputs.
    """

    @abstractmethod
    def plan(
        self,
        random_key: Optional[PRNGKeyArray] = None,
        state: Optional[AgentState] = None,
    ) -> Action:
        """Computes the next action.

        This method computes an action based on the planner's configuration and
        the optionally provided agent state and random key.

        Args:
            random_key: An optional JAX PRNG key. This is required for planners
                that have a stochastic component in their decision-making process.
            state: An optional `AgentState`. This is required for planners whose
                decisions depend on the agent's current internal state.

        Returns:
            The computed action to be taken by the agent.
        """
        raise NotImplementedError
