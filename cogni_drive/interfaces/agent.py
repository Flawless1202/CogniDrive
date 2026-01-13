"""Defines the JAX-native abstract interface for an agent.

This module provides the abstract base class (ABC) for a JAX-compatible
agent. The design follows a stateless, functional paradigm that is amenable to
transformations like `jax.jit` and `jax.vmap`. This interface is the symmetrical
counterpart to the `Environment` interface.

The key design principles are:
1.  `Agent`: A dataclass (PyTree) that holds the static, unchanging
    parameters of the agent.
2.  `AgentState`: A dataclass (PyTree) that holds the dynamic, per-step
    state of the agent.
3.  Stateless Methods: All methods (`initialize_state`, `plan`, `update_state`)
    are pure functions that operate on the agent's state. For stochastic agents,
    it is recommended that `Agent` holds a `random_seed` and `AgentState`
    holds a `PRNGKey` to be managed through these methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from jaxtyping import PRNGKeyArray
from flax.struct import dataclass
from jax import jit
import jax.random as jr

from cogni_drive.interfaces.action import Action
from cogni_drive.interfaces.sensation import Sensation


@dataclass
class AgentState:
    """An abstract base class for any internal state representation of an agent.

    This class serves as a type contract. Any concrete representation of an agent's
    internal state (e.g., a probabilistic belief, the hidden state of an RNN)
    should inherit from this class. For stochastic agents, this is the
    recommended place to include a `jax.random.PRNGKey` to be managed
    across steps.
    """


@dataclass
class Agent(ABC):
    """An abstract agent designed for JAX-based functional programming.

    This class itself is a PyTree containing the static configuration of the
    agent. Its methods are pure functions that operate on the agent's dynamic
    state, making them compatible with JAX transformations.
    """

    def initialize_state(
        self,
        sensation: Sensation,
        *,
        random_key: PRNGKeyArray | None = None,
    ) -> AgentState:
        """Initializes the agent's internal state from an initial sensation.

        This pure function creates and returns the initial `AgentState`. If the
        agent is stochastic, this method should use a `random_seed` from its
        configuration to generate the initial `PRNGKey` and include it in the
        returned state.

        Args:
            sensation: The initial sensation from the environment.
            random_key: An optional JAX PRNG key for stochastic initialization.

        Returns:
            The initial `AgentState` for the episode.
        """
        raise NotImplementedError

    @abstractmethod
    def plan(
        self,
        state: AgentState,
        *,
        random_key: PRNGKeyArray | None = None,
    ) -> Action:
        """Plans the next action based on the current internal state.

        This pure function queries the agent's current state to decide on the
        next action.

        Args:
            state: The current `AgentState` of the agent.
            random_key: An optional JAX PRNG key for stochastic planning.

        Returns:
            The action to be executed in the environment.
        """
        raise NotImplementedError

    @abstractmethod
    def update_state(
        self,
        state: AgentState,
        action: Action,
        sensation: Sensation,
        *,
        random_key: PRNGKeyArray | None = None,
    ) -> AgentState:
        """Updates the agent's state based on the last action and new sensation.

        This pure function takes the current state and new information and returns
        the updated state.

        Args:
            state: The current `AgentState` before the update.
            action: The action most recently executed by the agent.
            sensation: The new sensation received from the environment.
            random_key: An optional JAX PRNG key for stochastic state updates.

        Returns:
            The new `AgentState` after integrating the new information.
        """
        raise NotImplementedError


class AgentWrapper:
    """A stateful, generic wrapper for any stateless Agent class.

    This class provides a simple, stateful interface for any underlying
    functional and stateless JAX Agent. It manages the PRNG key, the
    current agent state, and the static configuration internally. This
    allows for a simpler API, hiding the complexities of JAX's functional
    paradigm (like explicit state passing and PRNG key management).

    The wrapper also handles the JIT compilation of the agent's core methods
    for high performance.
    """

    def __init__(self, agent: Agent, random_seed: int):
        """Initializes the stateful agent wrapper.

        Args:
            agent: The specific, stateless `Agent` class to be wrapped.
            random_seed: An integer seed to initialize the PRNG key.
        """
        self.agent = agent
        self.random_key = jr.PRNGKey(random_seed)
        self.state: AgentState | None = None

        # JIT-compile the agent's methods once during initialization.
        self._jitted_initialize_state = jit(self.agent.initialize_state)
        self._jitted_plan = jit(self.agent.plan)
        self._jitted_update_state = jit(self.agent.update_state)

    def initialize_state(self, sensation: Sensation) -> None:
        """Initializes the agent's internal state.

        This method should be called once at the beginning of each episode. It
        splits the internal PRNG key and calls the JIT-compiled
        `initialize_state` method of the wrapped agent. The new agent state is
        stored internally.

        Args:
            sensation: The initial sensation from the environment.
        """
        self.random_key, init_key = jr.split(self.random_key)
        self.state = self._jitted_initialize_state(
            sensation=sensation, random_key=init_key
        )

    def plan(self) -> Action:
        """Plans the next action based on the current internal state.

        Returns:
            The action to be executed in the environment.
        """
        if self.state is None:
            raise RuntimeError("Cannot plan before initializing agent state.")

        self.random_key, plan_key = jr.split(self.random_key)
        return self._jitted_plan(state=self.state, random_key=plan_key)

    def update_state(self, action: Action, sensation: Sensation) -> None:
        """Updates the agent's state based on the last action and new sensation.

        Args:
            action: The action most recently executed by the agent.
            sensation: The new sensation received from the environment.
        """
        if self.state is None:
            raise RuntimeError("Cannot update state before initializing it.")

        self.random_key, update_key = jr.split(self.random_key)
        self.state = self._jitted_update_state(
            state=self.state,
            action=action,
            sensation=sensation,
            random_key=update_key,
        )
