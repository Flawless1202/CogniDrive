"""Defines the abstract interface for perception models.

This module, part of the `blueprints` layer, establishes the foundational
contract for any perception component. The core responsibility of a perception
model is to transform raw, low-level sensory data (`Sensation`) into a
structured, semantically meaningful representation (`Observation`).

This module provides the base abstract classes for:
1.  `PerceptionConfig`: The static configuration for a perception model.
2.  `Observation`: The structured output data from a perception model.
3.  `PerceptionModel`: The perception model itself, which performs the
    transformation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from flax.struct import dataclass

from cogni_drive.interfaces.sensation import Sensation


@dataclass
class Observation:
    """An abstract base class for a structured observation.

    This dataclass serves as a contract for the output of a `PerceptionModel`.
    It represents the structured, semantically meaningful information that has
    been processed from a raw `Sensation`. This `Observation` is typically the
    primary input (evidence) for a world model's belief update step.
    """


@dataclass
class PerceptionModel(ABC):
    """An abstract base class for a perception model.

    This class defines the interface for a perception algorithm as a pure,
    stateless function namespace.

    Its primary responsibility is to process a `Sensation` and produce an
    `Observation` via the `perceive` method.
    """

    @abstractmethod
    def perceive(self, sensation: Sensation) -> Observation:
        """Processes a raw sensation to produce a structured observation.

        Args:
            sensation: The raw sensory data received from the environment.

        Returns:
            A structured `Observation` derived from the sensation.
        """
        raise NotImplementedError
