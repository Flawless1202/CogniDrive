"""Defines a specialized abstract interface and a CEM implementation for sampling-based planners.

This module provides:
1.  `SamplingBasedPlanner`: An intermediate abstract base class that extends the
    generic `Planner` interface. It is designed for planners that operate by
    sampling and evaluating policies against a black-box evaluation function.
2.  `CEMPlanner`: A concrete implementation of the Cross-Entropy Method (CEM)
    planner, which inherits from `SamplingBasedPlanner`.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Callable, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
from flax.struct import dataclass, field
from jaxtyping import ArrayLike, Float, PRNGKeyArray

from cogni_drive.core.common import Scalar
from cogni_drive.interfaces.action import Action, Policy
from cogni_drive.interfaces.agent import AgentState
from cogni_drive.blueprints.planners.base import Planner
from cogni_drive.blueprints.planners.utils import sample_policy_gaussian


@dataclass
class SamplingBasedPlanner(Planner):
    """An abstract base class for planners that optimize via sampling.

    This class provides a template for sampling-based planners like CEM and MPPI.
    It implements the generic planning pipeline:
    1. Preprocess the initial state.
    2. Inject a planning-specific hypothesis into the state.
    3. Initialize a policy distribution.
    4. Call a specialized method to refine the policy distribution.

    Subclasses must implement the `_refine_policy_distribution` method to
    define their specific optimization algorithm.

    Attributes:
        planning_horizon: The number of future timesteps in each policy sequence.
        num_policy_samples: The number of candidate policies to sample in each
            iteration.
        prior_mean: An array-like object defining the initial mean for each
            dimension of the action space (e.g., `(mean_ax, mean_ay)`).
        prior_std: An array-like object defining the initial standard deviation
            for each dimension of the action space (e.g., `(std_ax, std_ay)`).
    """

    planning_horizon: int = field(pytree_node=False)
    num_policy_samples: int = field(pytree_node=False)
    prior_mean: Float[ArrayLike, "dim"]
    prior_std: Float[ArrayLike, "dim"]

    def plan(
        self,
        random_key: PRNGKeyArray,
        state: AgentState,
        *,
        evaluate_fn: Callable[[PRNGKeyArray, AgentState, Policy], Scalar],
    ) -> Tuple[Action, Policy]:
        """Finds the optimal action by optimizing a policy against an evaluate_fn.

        Args:
            random_key: The JAX PRNG key for the planning process.
            state: The initial agent state for the planning process.
            evaluate_fn: A function that takes a PRNG key, a state, and a
                policy, and returns a scalar score (cost) to be *minimized*.

        Returns:
            A tuple containing the first action of the optimized policy and the
            full optimized policy sequence.
        """

        key_preprocess, key_inject, key_refine = jr.split(random_key, 3)

        # 1. Preprocess the state.
        planning_state = self.preprocess_state(key_preprocess, state)

        # 2. Inject hypotheses into the state for "what-if" analysis.
        planning_state = self.inject_hypothesis(key_inject, planning_state)

        # 3. Initialize the policy distribution (a Gaussian over action sequences).
        policy_mean, policy_log_std = self.initialize_policy_distribution()

        # 4. Refine the policy distribution using a subclass-specific algorithm.
        final_policy_mean = self._refine_policy_distribution(
            key_refine,
            planning_state,
            policy_mean,
            policy_log_std,
            evaluate_fn=evaluate_fn,
        )

        return (final_policy_mean[0], final_policy_mean)

    @abstractmethod
    def _refine_policy_distribution(
        self,
        random_key: PRNGKeyArray,
        planning_state: AgentState,
        policy_mean: Float[ArrayLike, "horizon dim"],
        policy_log_std: Float[ArrayLike, "horizon dim"],
        *,
        evaluate_fn: Callable[[PRNGKeyArray, AgentState, Policy], Scalar],
    ) -> Float[ArrayLike, "horizon dim"]:
        """Refines the policy distribution using a specific optimization algorithm.

        This is an abstract method that must be implemented by subclasses. It
        should contain the core optimization loop that iteratively improves
        the policy distribution based on scores from the `evaluate_fn`.

        Args:
            random_key: A JAX PRNG key for the refinement process.
            planning_state: The state used for policy evaluation.
            policy_mean: The initial mean of the policy distribution.
            policy_log_std: The initial log standard deviation of the policy
                distribution.
            evaluate_fn: The function used to score policies.

        Returns:
            The mean of the final, optimized policy distribution.
        """
        raise NotImplementedError

    def initialize_policy_distribution(
        self,
    ) -> Tuple[Float[ArrayLike, "horizon dim"], Float[ArrayLike, "horizon dim"]]:
        """Initializes the Gaussian distribution over policy sequences.

        This method creates the initial mean and log-standard-deviation for the
        policy distribution based on the prior values specified in the class.

        Returns:
            A tuple containing:
                policy_mean: The initial mean of the policy distribution.
                policy_log_std: The initial log standard deviation of the policy
                    distribution.
        """
        horizon = self.planning_horizon
        prior_mean_arr = jnp.array(self.prior_mean)
        prior_std_arr = jnp.array(self.prior_std)

        # Tile the 1D prior mean and std arrays to match the (horizon, dim) shape.
        policy_mean = jnp.tile(prior_mean_arr, (horizon, 1))
        policy_log_std = jnp.tile(jnp.log(prior_std_arr), (horizon, 1))

        return policy_mean, policy_log_std

    def preprocess_state(
        self,
        random_key: PRNGKeyArray,
        state: AgentState,
    ) -> AgentState:
        """A hook for preprocessing the state before planning.

        This base implementation performs no operations and returns the state as-is.
        Subclasses that require state-specific processing, such as resampling
        particles from a belief state, should override this method.

        Args:
            random_key: A JAX PRNG key for any stochastic preprocessing.
            state: The original agent state.

        Returns:
            The processed state to be used for planning.
        """
        return state

    def inject_hypothesis(
        self,
        random_key: PRNGKeyArray,
        state: AgentState,
    ) -> AgentState:
        """A hook for injecting hypotheses into the state for planning purposes.

        This method is called at the beginning of the planning process, after
        any preprocessing. It provides a mechanism to modify the agent's state
        (belief) with temporary, planning-specific assumptions.

        These injected hypotheses are local to the current planning cycle and do
        not affect the agent's persistent belief. This allows the planner to
        conduct "what-if" analyses—for instance, by simulating a worst-case
        scenario where an occluded pedestrian is assumed to exist—to generate
        more robust and safer plans without corrupting its factual belief about
        the world.

        The base implementation is a no-op and returns the state as-is.
        Subclasses should override this method to implement specific hypothesis
        injection logic.

        Args:
            random_key: A JAX PRNG key for any stochastic injection process.
            state: The agent state after preprocessing.

        Returns:
            The state with injected hypotheses, to be used for planning rollouts.
        """
        return state


@dataclass
class CEMPlanner(SamplingBasedPlanner):
    """A planner that implements the Cross-Entropy Method (CEM).

    This class provides a concrete implementation of the policy refinement step
    using the CEM algorithm. It iteratively refines a policy distribution by:
    1. Sampling a batch of policies.
    2. Evaluating them to get scores.
    3. Selecting an "elite" set of the best-performing policies.
    4. Updating the distribution mean and standard deviation towards the elite set.

    Attributes:
        planning_iterations: The number of optimization iterations to perform.
        planning_elite_fraction: The fraction of top-performing policies to
            select as the "elite set" for updating the policy distribution.
        smoothing_factor: A factor (alpha) for smoothing the update of the
            policy distribution's mean and standard deviation.
        min_policy_std: A minimum standard deviation to enforce, preventing the
            policy distribution from collapsing and ensuring continued exploration.
        early_exit_tolerance: A tolerance for early exit of the CEM optimization.
            If the change in the policy mean is less than this value, the
            optimization stops.
    """

    planning_iterations: int = field(pytree_node=False)
    planning_elite_fraction: float = field(pytree_node=False)
    smoothing_factor: float
    min_policy_std: float
    early_exit_tolerance: float = 0.01

    def _refine_policy_distribution(
        self,
        random_key: PRNGKeyArray,
        planning_state: AgentState,
        policy_mean: Float[ArrayLike, "horizon dim"],
        policy_log_std: Float[ArrayLike, "horizon dim"],
        *,
        evaluate_fn: Callable[[PRNGKeyArray, AgentState, Policy], Scalar],
    ) -> Float[ArrayLike, "horizon dim"]:
        """Refines the policy distribution using the CEM algorithm.

        This method executes the core CEM optimization loop. It iteratively
        updates a Gaussian policy distribution by fitting it to the elite set
        of policies from the previous generation. The loop terminates when the
        policy mean converges or the maximum number of iterations is reached.

        Args:
            random_key: A JAX PRNG key for the CEM loop.
            planning_state: The state used for policy evaluation.
            policy_mean: The initial mean of the policy distribution.
            policy_log_std: The initial log standard deviation of the policy
                distribution.
            evaluate_fn: The function used to score policies.
            cfg: The configuration for the CEM planner.

        Returns:
            The mean of the final, optimized policy distribution.
        """
        ns = self.num_policy_samples

        def _cond_fun(val):
            """Loop continues if iterations are not maxed out and mean hasn't converged."""
            _, _, _, i, mean_diff = val
            return jnp.logical_and(
                i < self.planning_iterations,
                mean_diff > self.early_exit_tolerance,
            )

        def _body_fun(val):
            """Performs one step of the CEM algorithm."""
            key_iter, mean_iter, log_std_iter, i, _ = val
            key_sample, key_eval, key_next_iter = jr.split(key_iter, 3)

            # a. Sample policies from the current distribution.
            policies = sample_policy_gaussian(key_sample, ns, mean_iter, log_std_iter)

            # b. Evaluate all policies in parallel, giving each a unique key.
            # This ensures that stochastic evaluations are independent, which is
            # crucial for Monte Carlo methods.
            scores = jax.vmap(evaluate_fn, in_axes=(0, None, 0))(
                jr.split(key_eval, ns), planning_state, policies
            )

            # c. Select the elite policies (those with the lowest cost).
            num_elite = int(self.planning_elite_fraction * ns)
            elite_indices = jnp.argsort(scores)[:num_elite]
            elite_policies = policies[elite_indices]

            # d. Update the policy distribution based on the elite set.
            new_mean = jnp.mean(elite_policies, axis=0)
            new_std = jnp.std(elite_policies, axis=0)

            # Smooth the update for stability.
            sf = self.smoothing_factor
            updated_mean = sf * new_mean + (1 - sf) * mean_iter
            updated_std = sf * new_std + (1 - sf) * jnp.exp(log_std_iter)

            # Enforce a minimum standard deviation for exploration.
            updated_std = jnp.maximum(updated_std, self.min_policy_std)
            updated_log_std = jnp.log(updated_std)

            # Calculate the change in mean for the convergence check.
            mean_diff = jnp.mean(jnp.abs(updated_mean - mean_iter))

            return key_next_iter, updated_mean, updated_log_std, i + 1, mean_diff

        # Run the optimization loop.
        # Initialize loop state: (key, mean, log_std, iteration, mean_difference)
        initial_val = (random_key, policy_mean, policy_log_std, 0, jnp.inf)
        _, final_policy_mean, _, _, _ = jax.lax.while_loop(
            _cond_fun, _body_fun, initial_val
        )

        return final_policy_mean


@dataclass
class CEMMPPIPlanner(SamplingBasedPlanner):
    """A planner that combines CEM with a final MPPI-style update.

    This hybrid approach aims to leverage the strengths of both methods:
    1. CEM is used for a few iterations to efficiently guide the search
        towards a high-performing region.
    2. An MPPI-style weighted average is used for the final policy update,
        which considers all samples and can lead to smoother and more robust
        control compared to the hard selection of an elite set.

    Attributes:
        cem_planning_iterations: The number of initial CEM iterations to perform.
        cem_planning_elite_fraction: The fraction of top policies for the CEM phase.
        cem_smoothing_factor: The smoothing factor for updating the distribution
            during the CEM phase.
        cem_min_policy_std: The minimum policy standard deviation to maintain
            exploration.
        cem_early_exit_tolerance: A tolerance for early exit of the CEM optimization.
        temperature: The temperature parameter for the final MPPI weighting. A
            lower value gives more weight to the best-scoring policies.
    """

    cem_planning_iterations: int = field(pytree_node=False)
    cem_planning_elite_fraction: float = field(pytree_node=False)
    cem_smoothing_factor: float
    cem_min_policy_std: float
    cem_early_exit_tolerance: float = 0.01
    temperature: float = 1.0

    def _refine_policy_distribution(
        self,
        random_key: PRNGKeyArray,
        planning_state: AgentState,
        policy_mean: Float[ArrayLike, "horizon dim"],
        policy_log_std: Float[ArrayLike, "horizon dim"],
        *,
        evaluate_fn: Callable[[PRNGKeyArray, AgentState, Policy], Scalar],
    ) -> Float[ArrayLike, "horizon dim"]:
        """Refines the policy distribution using a hybrid CEM-MPPI algorithm.

        This method first runs a small, fixed number of CEM iterations to
        quickly move the policy distribution towards a promising region. It
        then uses the samples and scores from the final CEM iteration to

        perform a single MPPI-style update. This re-uses the final set of
        samples, saving a computational step.

        Args:
            random_key: A JAX PRNG key for the refinement process.
            planning_state: The state used for policy evaluation.
            policy_mean: The initial mean of the policy distribution.
            policy_log_std: The initial log standard deviation of the policy
                distribution.
            evaluate_fn: The function used to score policies.

        Returns:
            The mean of the final, optimized policy distribution.
        """
        ns = self.num_policy_samples

        # --- Phase 1: Run N steps of CEM ---
        # The loop state carries all necessary information, including the
        # sampled policies from the last iteration, which will be reused.
        def _cem_cond_fun(val):
            """Loop for a fixed number of CEM iterations."""
            _, _, _, _, _, i, mean_diff = val
            return jnp.logical_and(
                i < self.cem_planning_iterations,
                mean_diff > self.cem_early_exit_tolerance,
            )

        def _cem_body_fun(val):
            """Performs one step of the CEM algorithm."""
            key_iter, mean_iter, log_std_iter, _, _, i, _ = val
            key_sample, key_eval, key_next_iter = jr.split(key_iter, 3)

            policies = sample_policy_gaussian(key_sample, ns, mean_iter, log_std_iter)

            scores = jax.vmap(evaluate_fn, in_axes=(0, None, 0))(
                jr.split(key_eval, ns), planning_state, policies
            )

            num_elite = int(self.cem_planning_elite_fraction * ns)
            elite_indices = jnp.argsort(scores)[:num_elite]
            elite_policies = policies[elite_indices]

            new_mean = jnp.mean(elite_policies, axis=0)
            new_std = jnp.std(elite_policies, axis=0)

            sf = self.cem_smoothing_factor
            updated_mean = sf * new_mean + (1 - sf) * mean_iter
            updated_std = sf * new_std + (1 - sf) * jnp.exp(log_std_iter)

            updated_std = jnp.maximum(updated_std, self.cem_min_policy_std)
            updated_log_std = jnp.log(updated_std)

            mean_diff = jnp.mean(jnp.abs(updated_mean - mean_iter))

            return (
                key_next_iter,
                updated_mean,
                updated_log_std,
                policies,
                scores,
                i + 1,
                mean_diff,
            )

        # State: (key, mean, log_std, policies, scores, iter_num, mean_diff)
        initial_policies_shape = (ns, policy_mean.shape[0], policy_mean.shape[1])
        initial_cem_val = (
            random_key,
            policy_mean,
            policy_log_std,
            jnp.zeros(initial_policies_shape),
            jnp.zeros((ns,)),
            0,
            jnp.inf,
        )
        _, _, _, final_policies, final_scores, _, _ = jax.lax.while_loop(
            _cem_cond_fun, _cem_body_fun, initial_cem_val
        )

        # --- Phase 2: Final MPPI-style weighted update ---
        # The policies and scores from the last CEM iteration are reused.
        # a. Compute weights using the MPPI formula.
        rho = jnp.min(final_scores)
        exp_weights = jnp.exp(-1.0 / self.temperature * (final_scores - rho))
        weights = exp_weights / jnp.sum(exp_weights)

        # b. Compute the final policy mean as a weighted average.
        final_policy_mean = jnp.average(final_policies, axis=0, weights=weights)

        return final_policy_mean


@dataclass
class MPPIPlanner(SamplingBasedPlanner):
    """A planner that implements the Model Predictive Path Integral (MPPI) algorithm.

    This planner iteratively refines a policy distribution by performing
    weighted averaging of all sampled policies at each step, guided by their
    evaluated scores. This "soft" update mechanism makes it robust, especially
    in complex environments with noisy cost functions or local minima.

    Attributes:
        planning_iterations: The number of optimization iterations to perform.
        temperature: The temperature parameter for MPPI weighting. A lower
            value gives more weight to the best-scoring policies, making the
            planner more greedy.
        smoothing_factor: A factor (alpha) for smoothing the update of the
            policy distribution's mean and standard deviation.
        min_policy_std: A minimum standard deviation to enforce, preventing the
            policy distribution from collapsing and ensuring continued exploration.
        early_exit_tolerance: A tolerance for early exit of the optimization.
            If the change in the policy mean is less than this value, the
            optimization stops.
    """

    planning_iterations: int = field(pytree_node=False)
    temperature: float
    smoothing_factor: float
    min_policy_std: float
    early_exit_tolerance: float = 0.01

    def _refine_policy_distribution(
        self,
        random_key: PRNGKeyArray,
        planning_state: AgentState,
        policy_mean: Float[ArrayLike, "horizon dim"],
        policy_log_std: Float[ArrayLike, "horizon dim"],
        *,
        evaluate_fn: Callable[[PRNGKeyArray, AgentState, Policy], Scalar],
    ) -> Float[ArrayLike, "horizon dim"]:
        """Refines the policy distribution using the iterative MPPI algorithm.

        Args:
            random_key: A JAX PRNG key for the refinement process.
            planning_state: The state used for policy evaluation.
            policy_mean: The initial mean of the policy distribution.
            policy_log_std: The initial log standard deviation of the policy
                distribution.
            evaluate_fn: The function used to score policies.

        Returns:
            The mean of the final, optimized policy distribution.
        """
        ns = self.num_policy_samples

        def _cond_fun(val):
            """Loop continues if iterations are not maxed out and mean hasn't converged."""
            _, _, _, i, mean_diff = val
            return jnp.logical_and(
                i < self.planning_iterations,
                mean_diff > self.early_exit_tolerance,
            )

        def _body_fun(val):
            """Performs one step of the MPPI algorithm."""
            key_iter, mean_iter, log_std_iter, i, _ = val
            key_sample, key_eval, key_next_iter = jr.split(key_iter, 3)

            # a. Sample policies from the current distribution.
            policies = sample_policy_gaussian(key_sample, ns, mean_iter, log_std_iter)

            # b. Evaluate all policies in parallel.
            scores = jax.vmap(evaluate_fn, in_axes=(0, None, 0))(
                jr.split(key_eval, ns), planning_state, policies
            )

            # c. Compute weights using the MPPI formula.
            rho = jnp.min(scores)
            exp_weights = jnp.exp(-1.0 / self.temperature * (scores - rho))
            weights = exp_weights / jnp.sum(exp_weights)

            # d. Update the policy distribution via weighted averaging.
            new_mean = jnp.average(policies, axis=0, weights=weights)
            variance = jnp.average((policies - new_mean) ** 2, axis=0, weights=weights)
            new_std = jnp.sqrt(variance)

            # Smooth the update for stability.
            sf = self.smoothing_factor
            updated_mean = sf * new_mean + (1 - sf) * mean_iter
            updated_std = sf * new_std + (1 - sf) * jnp.exp(log_std_iter)

            # Enforce a minimum standard deviation for exploration.
            updated_std = jnp.maximum(updated_std, self.min_policy_std)
            updated_log_std = jnp.log(updated_std)

            # Calculate the change in mean for the convergence check.
            mean_diff = jnp.mean(jnp.abs(updated_mean - mean_iter))

            return key_next_iter, updated_mean, updated_log_std, i + 1, mean_diff

        # Run the optimization loop.
        initial_val = (random_key, policy_mean, policy_log_std, 0, jnp.inf)
        _, final_policy_mean, _, _, _ = jax.lax.while_loop(
            _cond_fun, _body_fun, initial_val
        )

        return final_policy_mean
