"""Defines the data structures for actions and policies within the framework.

This module specifies the types for two key concepts:
1.  `Action`: The output from an agent that is intended to affect the
    environment. An `Action` is the data that crosses the Markov Blanket from the
    agent to the environment.
2.  `Policy`: A sequence of actions over a planning horizon. A policy is
    typically an internal concept to a planning-based agent, representing its
    plan.

The types defined here use `typing.NewType` to create conceptually distinct
"command" types (e.g., `CommandedAcceleration2D`) that are separate from the
purely physical types defined in the `core` layer. This enforces a clean
architectural separation between an agent's intent and the physical realization
of that intent in the environment.
"""

from __future__ import annotations

from typing import NewType, Union

from jaxtyping import ArrayLike, Float


CommandedAcceleration2D = NewType("CommandedAcceleration2D", Float[ArrayLike, "2"])
"""A command representing a desired 2D acceleration for a point-mass agent.

This is a distinct type used to represent an agent's *intent* to accelerate. It
is conceptually different from the `Acceleration2D` physical state defined in
`core.common`, even if they share the same underlying data structure.
"""

Action = Union[CommandedAcceleration2D]
"""A generic action type representing any action an agent can take.

This union type serves as the generic data structure for any action that crosses
the Markov Blanket to the environment. New, more complex action types (e.g.,
for controlling a vehicle with steering and throttle) should be added to this
union.
"""

AccelerationPolicy2D = Float[ArrayLike, "N 2"]
"""A policy defined as a sequence of commanded 2D accelerations.

This represents a plan consisting of `N` commanded acceleration vectors to be
executed over a future time horizon. This data structure is typically generated
and used internally by a planning agent.
"""

Policy = Union[AccelerationPolicy2D]
"""A generic policy type representing an agent's internal plan.

This union type serves as a generic data structure for different kinds of
policies. If agents with different planning outputs are developed, their
respective policy types should be added to this union.
"""
