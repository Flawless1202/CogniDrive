"""Defines the complete Active Inference agent for the occluded pedestrian task.

This module assembles the specific implementations of the perception model,
world model, planner, and evaluator blueprints into a concrete agent capable of
operating in the Occluded Pedestrian environment. It also defines the top-level
configuration dataclass that aggregates the configurations for all constituent
modules.
"""

from __future__ import annotations

from flax.struct import dataclass

from cogni_drive.systems.agents.generic.aif_agent import (
    ActiveInferenceAgent as BaseAgent,
)
from cogni_drive.systems.agents.occluded_pedestrian.evaluator import (
    PolicyEvaluator as OccludedPedestrianEvaluator,
    Preference,
)
from cogni_drive.systems.agents.occluded_pedestrian.perception import (
    PerceptionModel as OccludedPedestrianPerceptionModel,
)
from cogni_drive.systems.agents.occluded_pedestrian.planner import (
    Planner as OccludedPedestrianPlanner,
)
from cogni_drive.systems.agents.occluded_pedestrian.wm import (
    WorldModel as OccludedPedestrianWorldModel,
)


@dataclass
class Agent(BaseAgent):
    """An Active Inference agent specialized for the occluded pedestrian task.

    This class assembles the specific blueprint implementations that define the
    agent's behavior. It inherits the core decision-making loop from
    `ActiveInferenceAgent` and provides the concrete types for the perception
    model, world model, evaluator, and planner by implementing the required
    abstract methods.
    """

    world_model: OccludedPedestrianWorldModel
    evaluator: OccludedPedestrianEvaluator
    planner: OccludedPedestrianPlanner
    preference: Preference
    perception_model: OccludedPedestrianPerceptionModel
