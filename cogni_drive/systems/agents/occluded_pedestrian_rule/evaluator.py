"""Implements the concrete policy evaluator for the Occluded Pedestrian task.

This module defines the agent's specific objectives by providing concrete
implementations for the pragmatic and epistemic value functions used by the
`WorldModelEFEPolicyEvaluator`. It translates the abstract goals of Active
Inference into tangible driving behaviors.

Key Implementations:
    - `Preference`: A dataclass specifying the agent's desired driving state
      (e.g., target speed, lane position) and control costs, forming the basis
      for the pragmatic value.
    - `PolicyEvaluator`: The main class that implements the following:
        - `calculate_pragmatic_value_single_step`: Defines the agent's preference
          for stable driving and collision avoidance.
        - `calculate_epistemic_value_single_step`: Defines the agent's drive to
          resolve uncertainty about the pedestrian's presence and visibility.
"""

from __future__ import annotations

from functools import partial

from jaxtyping import PRNGKeyArray
import jax
import jax.numpy as jnp
from flax.struct import dataclass

from cogni_drive.core.common import Scalar, KinematicState2D, Position2D
from cogni_drive.core.geometry import Circle, Polygon, ModelRectangle
from cogni_drive.core.collision import (
    Entity,
    do_entities_collide,
    create_static_entity_from_shape,
)
from cogni_drive.systems.agents.generic.reactive_agent import AgentState
from cogni_drive.core.kinematic_models import pointmass_kinematic_model
from cogni_drive.interfaces.action import Policy, CommandedAcceleration2D
from cogni_drive.blueprints.evaluators.base import (
    Preference as BasePreference,
    PolicyEvaluator as BasePolicyEvaluator,
)


# A large negative value used as a penalty for predicted collisions.
_CONFLICT_PENALTY = 1e3


@dataclass
class Preference(BasePreference):
    """Defines the agent's driving preferences for the occluded pedestrian task.

    These parameters collectively define a weighted quadratic cost function over the
    agent's state and control inputs. The evaluator uses these to calculate a
    cost that encourages smooth driving, staying centered in the lane, and
    maintaining a target velocity.

    Attributes:
        y_target: The desired target for the ego vehicle's y-axis position.
        y_weight: The weight for the y-axis position cost.
        vx_target: The desired target for the ego vehicle's x-axis velocity.
        vx_weight: The weight for the x-axis velocity cost.
        ax_target: The desired target for the ego vehicle's x-axis acceleration.
        ax_weight: The weight for the x-axis acceleration cost.
        ay_target: The desired target for the ego vehicle's y-axis acceleration.
        ay_weight: The weight for the y-axis acceleration cost.
    """

    y_target: float
    y_weight: float
    vx_cruise_target: float
    vx_near_occlusion_target: float
    near_occlusion_distance: float
    vx_weight: float
    ax_target: float
    ax_weight: float
    ay_target: float
    ay_weight: float


@dataclass
class PolicyEvaluator(BasePolicyEvaluator):
    """A policy evaluator for the Occluded Pedestrian task.

    This class provides the concrete implementations for the single-step
    pragmatic and epistemic value functions, defining the agent's specific
    objectives in this environment.
    """

    dt: float
    ego_width: float
    ego_height: float
    ped_safe_distance: float
    safe_dist_penalty_strength: float
    discount_factor: float = 0.95

    def evaluate(
        self,
        random_key: PRNGKeyArray,
        init_state: AgentState,
        policy: Policy,
        *,
        preference: Preference | None = None,
    ) -> Scalar:
        """
        Evaluates a policy by simulating its execution and calculating a total cost.

        The cost is the sum of pragmatic costs (deviation from preferences) and
        safety costs (collisions and proximity to pedestrians) over the policy horizon.

        Args:
            random_key: A JAX PRNG key (unused in this deterministic evaluator).
            init_state: The initial state of the agent.
            policy: The action sequence (policy) to be evaluated.
            cfg: The configuration for the policy evaluator.
            preference: The agent's driving preferences.

        Returns:
            A scalar representing the total cost of the policy (lower is better).
        """
        # Jax's scan function is used to efficiently roll out the trajectory
        # over the policy's time horizon.
        rollout_fn = partial(
            self._rollout_step,
            occluder_shape=init_state.observation.occluder_shape,
            pedestrian_pos=init_state.observation.pedestrian_position,
            preference=preference,
        )

        # The initial state for the scan is the agent's kinematic state and a zero cost.
        initial_carry = (init_state.observation.ego_kinematics, 0.0)
        # The scan iterates over the actions in the policy.
        _, total_cost = jax.lax.scan(rollout_fn, initial_carry, policy)

        horizon_length = policy.shape[0]
        discounts = self.discount_factor ** jnp.arange(horizon_length)
        total_cost = jnp.sum(discounts * total_cost)

        return jnp.sum(total_cost)

    def _rollout_step(
        self,
        carry: tuple,
        action: CommandedAcceleration2D,
        *,
        occluder_shape: Polygon,
        pedestrian_pos: Position2D,
        preference: Preference,
    ) -> tuple[tuple, Scalar]:
        """
        Performs a single step of the simulation and cost calculation.

        Args:
            carry: A tuple containing the current kinematic state and accumulated cost.
            action: The acceleration to apply at this step.
            occluder_shape: The shape of the occluder.
            pedestrian_pos: The position of the pedestrian.
            preference: The agent's driving preferences.

        Returns:
            A tuple containing the new state and the cost for this step.
        """
        current_kinematics, _ = carry

        # 1. Propagate the kinematic model forward by one time step.
        next_kinematics = pointmass_kinematic_model(
            state=current_kinematics,
            acceleration=action,
            dt=self.dt,
        )

        # 2. Calculate the costs for the current state and action.
        pragmatic_cost = self._calculate_pragmatic_cost(
            kinematics=current_kinematics,
            occluder_shape=occluder_shape,
            action=action,
            preference=preference,
        )
        safety_cost = self._calculate_safety_cost(
            kinematics=current_kinematics,
            occluder_shape=occluder_shape,
            pedestrian_pos=pedestrian_pos,
        )

        total_cost = pragmatic_cost + safety_cost

        # 3. Return the new state and the cost for this step.
        return (next_kinematics, total_cost), total_cost

    def _calculate_pragmatic_cost(
        self,
        kinematics: KinematicState2D,
        occluder_shape: Polygon,
        action: CommandedAcceleration2D,
        preference: Preference,
    ) -> Scalar:
        """
        Calculates the cost based on deviation from driving preferences.
        """
        # A weighted quadratic cost function. Each term penalizes the squared
        # deviation from a target value, scaled by its importance (weight).
        cost_y = (
            preference.y_weight * (kinematics.position[1] - preference.y_target) ** 2
        )
        vx_target = jax.lax.cond(
            (kinematics.position[0] - occluder_shape.bounding_box[2] < 0)
            & (
                kinematics.position[0] - occluder_shape.bounding_box[2]
                > -preference.near_occlusion_distance
            ),
            lambda: preference.vx_near_occlusion_target,
            lambda: preference.vx_cruise_target,
        )

        cost_vx = preference.vx_weight * (kinematics.velocity[0] - vx_target) ** 2
        cost_ax = preference.ax_weight * (action[0] - preference.ax_target) ** 2
        cost_ay = preference.ay_weight * (action[1] - preference.ay_target) ** 2

        return cost_y + cost_vx + cost_ax + cost_ay

    def _calculate_safety_cost(
        self,
        kinematics: KinematicState2D,
        occluder_shape: Polygon,
        pedestrian_pos: Position2D,
    ) -> Scalar:
        """
        Calculates the cost related to collision avoidance and safe distancing.
        """
        # Create dynamic entities for the ego vehicle and pedestrian
        ego_entity = Entity(
            kinematics=kinematics,
            model_shape=ModelRectangle(width=self.ego_width, height=self.ego_height),
        )

        occluder_entity = create_static_entity_from_shape(occluder_shape)

        ped_entity = create_static_entity_from_shape(
            Circle(center=pedestrian_pos, radius=self.ped_safe_distance)
        )

        # Check for collisions
        collides_with_occluder = do_entities_collide(
            ego_entity, occluder_entity, dt=self.dt
        )
        collides_with_ped = do_entities_collide(ego_entity, ped_entity, dt=self.dt)

        collision_cost = jnp.where(
            collides_with_occluder | collides_with_ped, _CONFLICT_PENALTY, 0.0
        )

        # Add a penalty for being too close to the pedestrian
        dist_to_ped = jnp.linalg.norm(kinematics.position - pedestrian_pos)
        # Penalty increases as distance decreases, capped at a small value to avoid infinity.
        safe_dist_cost = self.safe_dist_penalty_strength / (dist_to_ped + 1e-6)

        return collision_cost + safe_dist_cost
