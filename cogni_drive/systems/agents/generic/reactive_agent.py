from __future__ import annotations

from abc import abstractmethod

from flax.struct import dataclass
from jaxtyping import PRNGKeyArray

from cogni_drive.interfaces.action import Action
from cogni_drive.interfaces.agent import Agent, AgentState
from cogni_drive.interfaces.sensation import Sensation
from cogni_drive.blueprints.perceptions.base import Observation, PerceptionModel
from cogni_drive.blueprints.evaluators.base import PolicyEvaluator, Preference
from cogni_drive.blueprints.planners.sampling_based import SamplingBasedPlanner


@dataclass
class ReactiveAgentState(AgentState):
    """State for the Reactive Agent."""

    observation: Observation


class ReactiveAgent(Agent):

    evaluator: PolicyEvaluator
    planner: SamplingBasedPlanner
    preference: Preference | None
    perception_model: PerceptionModel

    def initialize_state(
        self,
        sensation: Sensation,
        *,
        random_key: PRNGKeyArray,
    ) -> ReactiveAgentState:
        observation: Observation = self.perception_model.perceive(sensation)
        return ReactiveAgentState(observation=observation)

    def plan(
        self, state: AgentState, *, random_key: PRNGKeyArray | None = None
    ) -> Action:
        evaluate_fn = self.evaluator.evaluate_fn(preference=self.preference)
        return self.planner.plan(random_key, state, evaluate_fn=evaluate_fn)

    def update_state(
        self,
        state: AgentState,
        action: Action,
        sensation: Sensation,
        *,
        random_key: PRNGKeyArray | None = None,
    ) -> AgentState:
        observation: Observation = self.perception_model.perceive(sensation)
        return ReactiveAgentState(observation=observation)
