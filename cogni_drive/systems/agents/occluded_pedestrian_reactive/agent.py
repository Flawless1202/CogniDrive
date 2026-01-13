"""Defines the complete Active Inference agent for the occluded pedestrian task.

This module assembles the specific implementations of the perception model,
world model, planner, and evaluator blueprints into a concrete agent capable of
operating in the Occluded Pedestrian environment. It also defines the top-level
configuration dataclass that aggregates the configurations for all constituent
modules.
"""

from __future__ import annotations

from flax.struct import dataclass


from cogni_drive.systems.agents.generic.reactive_agent import (
    ReactiveAgent as BaseAgent,
    ReactiveAgentState as BaseAgentState,
)
from cogni_drive.systems.agents.occluded_pedestrian_reactive.evaluator import (
    PolicyEvaluator as OccludedPedestrianEvaluator,
    Preference,
)
from cogni_drive.systems.agents.occluded_pedestrian_reactive.perception import (
    PerceptionModel as OccludedPedestrianPerceptionModel,
    Observation,
)
from cogni_drive.blueprints.planners.sampling_based import (
    CEMMPPIPlanner as OccludedPedestrianPlanner,
)


@dataclass
class AgentState(BaseAgentState):
    observation: Observation


@dataclass
class Agent(BaseAgent):
    """An Active Inference agent specialized for the occluded pedestrian task.

    This class assembles the specific blueprint implementations that define the
    agent's behavior. It inherits the core decision-making loop from
    `ActiveInferenceAgent` and provides the concrete types for the perception
    model, world model, evaluator, and planner by implementing the required
    abstract methods.
    """

    evaluator: OccludedPedestrianEvaluator
    planner: OccludedPedestrianPlanner
    preference: Preference
    perception_model: OccludedPedestrianPerceptionModel
