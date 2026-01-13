"""Defines the JAX-native abstract interface for an environment.

This module provides the abstract base class (ABC) for a JAX-compatible
environment. The design follows a stateless, functional paradigm that is amenable
to transformations like `jax.jit` and `jax.vmap` for high-performance simulation.

The key design principles are:
1.  `Environment`: A dataclass (PyTree) that holds the static, unchanging
    parameters of the environment.
2.  `EnvironmentState`: A dataclass (PyTree) that holds the dynamic, per-step
    state of the environment.
3.  Stateless Methods: `reset` and `step` are pure functions that operate on the
    environment's state. For stochastic environments, it is recommended that the
    `EnvironmentConfig` contains a `random_seed` and the `EnvironmentState`
    contains a `PRNGKey` to be managed through these methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

from jaxtyping import PRNGKeyArray
from jax import jit
import jax.random as jr
from flax.struct import dataclass

from cogni_drive.interfaces.action import Action
from cogni_drive.interfaces.sensation import Sensation


@dataclass
class EnvironmentState:
    """An abstract base class for the dynamic state of an environment.

    This dataclass serves as a contract for the state that is updated at each
    timestep. Concrete environment implementations must subclass this to define
    the specific structure of their state. For stochastic environments, this is
    the recommended place to include a `jax.random.PRNGKey` to be managed
    across steps.
    """


@dataclass
class Environment(ABC):
    """An abstract environment designed for JAX-based functional programming.

    This class itself is a PyTree containing the static configuration of the
    environment. Its methods, `reset` and `step`, are pure functions that
    operate on the environment's dynamic state, making them compatible with
    JAX transformations.
    """

    @abstractmethod
    def reset(
        self,
        *,
        random_key: PRNGKeyArray | None = None,
    ) -> Tuple[EnvironmentState, Sensation, Dict[str, Any]]:
        """Resets the environment to a new initial state.

        This pure function creates and returns the initial state and sensation
        for a new episode. If the environment is stochastic, this method should
        use a `random_seed` from its configuration to generate the initial
        `PRNGKey` and include it in the returned `EnvironmentState`.

        Args:
            random_key: An optional JAX PRNG key for stochastic resets.
            cfg: The optional static configuration of the environment.

        Returns:
            A tuple containing:
                state: The initial `EnvironmentState` of the new episode.
                sensation: The initial sensation perceived by the agent.
                info: A dictionary with auxiliary diagnostic information.
        """
        raise NotImplementedError

    @abstractmethod
    def step(
        self,
        state: EnvironmentState,
        action: Action,
        *,
        random_key: PRNGKeyArray | None = None,
    ) -> Tuple[EnvironmentState, Sensation, float, bool, bool, Dict[str, Any]]:
        """Advances the environment by one timestep.

        This pure function takes the current state and an agent's action and
        returns the next state and other feedback.

        Args:
            state: The current `EnvironmentState` of the environment.
            action: The action submitted by the agent.
            random_key: An optional JAX PRNG key for stochastic transitions.

        Returns:
            A tuple containing:
                state: The new `EnvironmentState` after the step.
                sensation: The sensation from the new state.
                reward: A scalar feedback signal.
                terminated: A boolean flag indicating if the episode has ended.
                truncated: A boolean flag indicating if the episode was cut short.
                info: A dictionary with auxiliary diagnostic information.
        """
        raise NotImplementedError


class EnvironmentWrapper:
    """A stateful, generic wrapper for any stateless Environment class.

    This class provides a familiar, OpenAI Gym-like interface for any underlying
    functional and stateless JAX Environment. It manages the PRNG key, the
    current environment state, and the static configuration internally. This
    allows for a simpler, stateful API with `reset()` and `step(action)`
    methods, hiding the complexities of JAX's functional paradigm.

    The wrapper also handles the JIT compilation of the environment's `reset`
    and `step` functions for high performance.
    """

    def __init__(self, env: Environment, random_seed: int):
        """Initializes the stateful environment wrapper.

        Args:
            env: The specific, stateless `Environment` class to be wrapped.
            random_seed: An integer seed to initialize the PRNG key.
            cfg: The static configuration for the environment.
        """
        self.env = env
        self.random_key = jr.PRNGKey(random_seed)
        self.state: EnvironmentState | None = None

        # JIT-compile the environment's methods once during initialization.
        self._jitted_reset = jit(env.reset)
        self._jitted_step = jit(env.step)

    def reset(self) -> Tuple[Sensation, Dict[str, Any]]:
        """Resets the environment to an initial state.

        This method splits the internal PRNG key, using one part for the reset
        operation and updating the internal key state with the other part. The
        new environment state is stored internally.

        Returns:
            A tuple containing the initial sensation and an info dictionary.
        """
        self.random_key, reset_key = jr.split(self.random_key)
        self.state, sensation, info = self._jitted_reset(random_key=reset_key)
        return sensation, info

    def step(
        self, action: Action
    ) -> Tuple[Sensation, float, bool, bool, Dict[str, Any]]:
        """Advances the environment by one timestep.

        This method splits the internal PRNG key and uses the current internal
        state to perform a step. The resulting new state is stored internally,
        and the other environment outputs are returned.

        Args:
            action: The action submitted by the agent.

        Returns:
            A tuple containing:
                sensation: The sensation from the new state.
                reward: A scalar feedback signal.
                terminated: A boolean flag indicating if the episode has ended.
                truncated: A boolean flag indicating if the episode was cut short.
                info: A dictionary with auxiliary diagnostic information.
        """
        if self.state is None:
            raise RuntimeError("Cannot step in an environment that has not been reset.")

        self.random_key, step_key = jr.split(self.random_key)
        (
            self.state,
            sensation,
            reward,
            terminated,
            truncated,
            info,
        ) = self._jitted_step(state=self.state, action=action, random_key=step_key)
        return sensation, reward, terminated, truncated, info
