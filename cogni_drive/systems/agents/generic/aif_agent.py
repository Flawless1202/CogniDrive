"""Defines a generic, reusable agent based on the Active Inference framework.

This module provides a high-level agent class, `ActiveInferenceAgent`, that
encapsulates the core perception-belief-planning loop. It follows a compositional
design, orchestrating a set of functional, JAX-compatible blueprint modules to
make decisions.
"""

from __future__ import annotations

from flax.struct import dataclass
from jaxtyping import PRNGKeyArray

from cogni_drive.interfaces.action import Action
from cogni_drive.interfaces.agent import Agent
from cogni_drive.interfaces.sensation import Sensation
from cogni_drive.blueprints.evaluators.base import PolicyEvaluator, Preference
from cogni_drive.blueprints.perceptions.base import Observation, PerceptionModel
from cogni_drive.blueprints.planners.sampling_based import SamplingBasedPlanner
from cogni_drive.blueprints.wms.base import Belief, WorldModel


@dataclass
class ActiveInferenceAgent(Agent):
    """A generic agent that makes decisions by minimizing Expected Free Energy.

        This class serves as a high-level compositional agent. It orchestrates a
        set of functional, JAX-compatible blueprint modules for perception, belief
        updates, and planning. It implements the `Agent` interface, providing a
        concrete structure for the active inference loop.

        This compositional design is enforced by requiring subclasses to implement
        the abstract methods `perception_model`, `world_model`, `evaluator`, and
        `planner`. These methods statically define which blueprint modules the
        agent uses, allowing for flexible combinations without subclassing this
    .   agent's core logic.
    """

    world_model: WorldModel
    evaluator: PolicyEvaluator
    planner: SamplingBasedPlanner
    preference: Preference | None
    perception_model: PerceptionModel

    def initialize_state(
        self,
        sensation: Sensation,
        *,
        random_key: PRNGKeyArray,
    ) -> Belief:
        """Initializes the agent's belief state from the first sensation.

        This method orchestrates the first step of the agent's life cycle. It
        uses the perception model to convert the raw initial sensation into a
        structured observation, and then calls the world model to create the
        initial belief state (e.g., a particle cloud).

        Args:
            sensation: The initial sensation from the environment.
            random_key: A JAX PRNG key for stochastic belief initialization.

        Returns:
            The initial `Belief` of the agent.
        """
        observation: Observation = self.perception_model.perceive(sensation)
        return self.world_model.initialize_belief(random_key, observation)

    def plan(self, state: Belief, *, random_key: PRNGKeyArray) -> Action:
        """Plans the next action based on the current belief state.

        This method uses the planner to find the best action. It demonstrates a
        key aspect of this compositional design by creating an `evaluate_fn` on
        the fly. This function, with the evaluator and world model configurations
        "baked in", is then passed to the planner as the objective to be
        minimized.

        Args:
            state: The current `Belief` of the agent.
            random_key: A JAX PRNG key for the stochastic planning process.


        Returns:
            The optimal action to be executed in the environment.
        """
        evaluate_fn = self.evaluator.evaluate_fn(
            preference=self.preference, world_model=self.world_model
        )
        return self.planner.plan(random_key, state, evaluate_fn=evaluate_fn)

    def update_state(
        self,
        state: Belief,
        action: Action,
        sensation: Sensation,
        *,
        random_key: PRNGKeyArray,
    ) -> Belief:
        """Updates the agent's belief based on an action and a new sensation.

        This method performs the belief update step. It first perceives the new
        sensation to get a structured observation, then uses the world model
        to perform a Bayesian update (e.g., a particle filter step),
        incorporating the new information to form a posterior belief.

        Args:
            state: The prior `Belief` (before the update).
            action: The action that was most recently executed.
            sensation: The new sensation received from the environment after
                executing the action.
            random_key: A JAX PRNG key for any stochastic processes in the update
                (e.g., resampling).

        Returns:
            The updated (posterior) `Belief`.
        """
        observation: Observation = self.perception_model.perceive(sensation)
        return self.world_model.update_belief(random_key, state, action, observation)
