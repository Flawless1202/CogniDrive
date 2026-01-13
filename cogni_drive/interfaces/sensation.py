"""Defines the data structures for sensations within the Markov Blanket.

This module specifies the base dataclass for sensations, which are the inputs
from an environment that an agent perceives. A `Sensation` is the data that
crosses the Markov Blanket from the environment to the agent. It represents the
totality of information an agent has about the environment at a given timestep.
"""

from __future__ import annotations

from flax.struct import dataclass


@dataclass
class Sensation:
    """Base dataclass for an environment sensation.

    This class serves as an abstract base for all sensation data structures.
    Specific environments must subclass it to define the concrete structure
    of the information they provide to the agent.

    A sensation is the agent's sole source of information about the environment's
    state. In partially observable scenarios, the sensation is a noisy and
    incomplete projection of the true world state.
    """

    pass
