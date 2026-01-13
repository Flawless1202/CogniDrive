"""Implements the specific planner for the Occluded Pedestrian agent system.

This module provides a concrete implementation of the CEM planner blueprint for
the occluded pedestrian task. It specializes the generic `CEMPlanner` by
implementing two key hooks:
1.  `inject_hypothesis`: To inject "what-if" scenarios into the belief state
    for more robust planning.
2.  `preprocess_state`: To handle the particle-based `Belief` state by
    resampling particles before planning rollouts.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
from flax.struct import dataclass, field
from jaxtyping import PRNGKeyArray

# from cogni_drive.blueprints.planners.sampling_based import (
#     CEMPlanner as BasePlanner,
#     CEMPlannerConfig as BasePlannerConfig,
# )
from cogni_drive.blueprints.planners.sampling_based import CEMMPPIPlanner as BasePlanner
from cogni_drive.systems.agents.occluded_pedestrian.wm import Belief


@dataclass
class Planner(BasePlanner):
    """A CEM planner specialized for the occluded pedestrian's particle belief.

    This planner extends the generic `CEMPlanner` by providing a concrete
    implementation of the `preprocess_state` hook. This implementation is
    essential for bridging the particle-based world model with the planner,
    as it performs weighted resampling of the belief's particles.

    Attributes:
        num_planning_particles: The number of particles to resample from the
            belief state for each planning cycle. This controls the resolution
            of the state representation used for the planner's rollouts.
        maneuver_abnormal_prob: The total probability mass to assign to
            hypothetical abnormal maneuvers during hypothesis injection. Half of
            this probability will be assigned to mode 1, and half to mode 2.
    """

    num_planning_particles: int = field(pytree_node=False, default=300)
    maneuver_abnormal_prob: float = field(pytree_node=False, default=0.1)

    def inject_hypothesis(self, random_key: PRNGKeyArray, state: Belief) -> Belief:
        """Injects hypothetical maneuver modes into the belief for robust planning.

        This function creates a temporary, hypothetical belief state by forcing a
        small fraction of particles into abnormal maneuver modes. It is a key
        component for "what-if" analysis during planning, allowing the agent to
        consider and prepare for unlikely but high-risk pedestrian behaviors
        (e.g., sudden swerves) without corrupting its persistent, factual belief.

        This implementation is compatible with JAX's JIT compiler. It constructs
        the mode assignments using only JAX array operations, avoiding Python
        lists and control flow that cannot be traced.

        Args:
            random_key: A JAX PRNG key for the stochastic selection process.
            state: The original `Belief` state from the world model.

        Returns:
            A new `Belief` state with a fraction of its particles assigned to
            hypothetical maneuver modes, ready for planning rollouts.
        """
        num_particles = state.particles.weights.shape[0]
        maneuver_abnormal_prob = self.maneuver_abnormal_prob
        (key_shuffle,) = jr.split(random_key, 1)

        # 1. Define the number of abnormal modes and calculate particles per mode.
        # This must be done with JAX operations to be JIT-compatible.
        num_abnormal_modes = 3  # 1: Accel, 2: Decel, 3: Still
        num_per_mode = int(num_particles * maneuver_abnormal_prob / num_abnormal_modes)
        num_abnormal_total = num_abnormal_modes * num_per_mode

        # 2. Construct the assignments for maneuver modes and aggression levels.
        # These are constructed independently and then shuffled together to ensure
        # that abnormal particles get both an abnormal mode and an abnormal aggression.

        # --- Maneuver Mode Assignments ---
        abnormal_modes = jnp.arange(1, num_abnormal_modes + 1, dtype=jnp.int32)
        abnormal_maneuver_assignments = jnp.repeat(abnormal_modes, num_per_mode)

        # --- Aggression Level Assignments ---
        aggression_levels = jnp.array([0.25, 0.5, 0.75, 1.0], dtype=jnp.float32)
        num_aggression_levels = aggression_levels.shape[0]
        num_per_aggression = num_abnormal_total // num_aggression_levels
        abnormal_aggression_assignments = jnp.repeat(
            aggression_levels, num_per_aggression
        )
        # To ensure the total number is correct, pad with the lowest aggression
        num_to_pad = num_abnormal_total - abnormal_aggression_assignments.shape[0]
        padding = jnp.full(num_to_pad, aggression_levels[0])
        abnormal_aggression_assignments = jnp.concatenate(
            [abnormal_aggression_assignments, padding]
        )

        # --- Normal Particle Assignments ---
        num_normal_particles = num_particles - num_abnormal_total
        normal_maneuver_assignments = jnp.zeros(num_normal_particles, dtype=jnp.int32)
        normal_aggression_assignments = jnp.zeros(
            num_normal_particles, dtype=jnp.float32
        )

        # --- Combine and Shuffle ---
        # Combine abnormal and normal assignments
        maneuver_assignments = jnp.concatenate(
            [abnormal_maneuver_assignments, normal_maneuver_assignments]
        )
        aggression_assignments = jnp.concatenate(
            [abnormal_aggression_assignments, normal_aggression_assignments]
        )

        # Shuffle both assignments with the same key to maintain the pairing,
        # ensuring abnormal particles are assigned to the same random indices.
        new_maneuver_modes = jr.permutation(key_shuffle, maneuver_assignments)
        new_aggression_levels = jr.permutation(key_shuffle, aggression_assignments)

        # 4. Return a new belief state with the updated particle hypotheses.
        new_particles = state.particles.replace(
            maneuver_modes=new_maneuver_modes,
            aggression_level=new_aggression_levels,
        )
        return state.replace(particles=new_particles)

    def preprocess_state(self, random_key: PRNGKeyArray, state: Belief) -> Belief:
        """Resamples the particle belief to prepare it for planning rollouts.

        This method implements a crucial step for planning with a particle-based
        belief. Before the planner simulates future trajectories, this function
        draws a new, fixed-size set of particles from the current belief.

        The resampling is weighted, meaning particles with higher weights (which
        represent more likely hypotheses of the world state) are more likely to
        be selected. After resampling, the new particle set is given uniform
        weights, providing an unweighted set of state hypotheses for the
        planner's rollouts.

        Args:
            random_key: A JAX PRNG key for the stochastic resampling process.
            state: The original `Belief` state, containing a weighted set of
                particles.

        Returns:
            A new `Belief` state where the particles have been resampled and
            re-weighted to a uniform distribution, ready for planning.
        """
        num_particles = self.num_planning_particles
        weights = state.particles.weights

        # Perform weighted sampling to select particle indices.
        selected_indices = jr.choice(
            random_key, a=len(weights), shape=(num_particles,), replace=True, p=weights
        )

        # Gather the selected particles for all fields in the particles PyTree.
        planning_particles = jax.tree.map(
            lambda x: x[selected_indices], state.particles
        )

        # Reset weights to a uniform distribution for the new particle set.
        uniform_weights = jnp.ones(num_particles) / num_particles
        planning_particles = planning_particles.replace(weights=uniform_weights)

        return state.replace(particles=planning_particles)
