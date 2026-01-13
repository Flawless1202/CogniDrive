"""A generic simulation runner for agent-environment interactions."""

from typing import Callable, List

import jax
import jax.numpy as jnp
import jax.random as jr

from cogni_drive.blueprints.perceptions.base import Observation
from cogni_drive.blueprints.wms.base import Belief, PredictedObservation
from cogni_drive.interfaces.action import Action
from cogni_drive.interfaces.agent import Agent
from cogni_drive.interfaces.environment import (
    Environment,
    EnvironmentState,
    EnvironmentWrapper,
)


def rollout_simulation(
    random_seed: int,
    env: Environment,
    agent: Agent,
    num_steps: int = 150,
):
    """Inner JIT-compiled function to run the simulation loop.

    This function contains the core logic for the simulation, designed to be
    compiled by JAX for performance. It initializes the environment and agent,
    then uses `jax.lax.scan` to efficiently loop through the simulation steps.

    Args:
        random_seed: The random seed for this specific rollout.
        env_cfg: The environment configuration.
        agent_cfg: The agent configuration.
        num_steps: The number of simulation steps.

    Returns:
        A tuple containing PyTrees for all historical data, where each leaf
        has a leading time dimension:
        - historical_env_states: The true state of the environment over time.
        - historical_observations: The agent's perceptions over time.
        - historical_actions: The actions taken by the agent over time.
        - historical_beliefs: The agent's belief state over time.
        - historical_agent_observations: The agent's predicted observations.
    """
    # Split the master key for environment and agent initialization.
    key_env, key_agent = jr.split(jr.PRNGKey(random_seed))

    # Initialize the environment to get the starting state and sensation.
    env_state, sensation, _ = env.reset(random_key=key_env)

    # Split the agent key for initialization and the main simulation loop.
    key_agent_init, key_agent_loop = jr.split(key_agent)

    # Initialize the agent's belief state based on the first sensation.
    agent_belief = agent.initialize_state(sensation, random_key=key_agent_init)

    def _body_fn(carry, _):
        """The body function for `jax.lax.scan`, executing one step."""
        key_loop, env_state, agent_belief = carry

        # Split the loop key for different stochastic operations in this step.
        key_plan, key_update, key_step, key_loop = jr.split(key_loop, 4)

        # 1. Agent plans an action based on its current belief.
        action, action_all = agent.plan(agent_belief, random_key=key_plan)

        # 2. Environment executes the action and returns a new sensation.
        env_state, sensation, _, terminated, truncated, _ = env.step(
            env_state, action, random_key=key_step
        )

        # The agent's perception model processes the raw sensation.
        observation = agent.perception_model.perceive(sensation)

        # 3. Agent updates its belief based on the action and new sensation.
        agent_belief = agent.update_state(
            agent_belief, action, sensation, random_key=key_update
        )

        # The agent's world model generates a predicted observation from the belief.
        # agent_observation = agent.world_model.observation_model(
        #     None, agent_belief
        # )

        # Return the new state for the next iteration and the historical data.
        return (key_loop, env_state, agent_belief), (
            env_state,
            observation,
            action,
            action_all,
            agent_belief,
            # agent_observation,
        )

    # Use jax.lax.scan for an efficient, compilable simulation loop.
    _, outputs = jax.lax.scan(
        _body_fn, (key_agent_loop, env_state, agent_belief), jnp.arange(num_steps)
    )

    return outputs


def run_simulation(
    random_seed: int,
    env: Environment,
    agent: Agent,
    visualize: (
        List[
            Callable[
                [
                    EnvironmentState,
                    Observation,
                    Action,
                    Belief,
                    PredictedObservation,
                    EnvironmentWrapper,
                ],
                None,
            ]
        ]
        | None
    ) = None,
    num_steps: int = 150,
):
    """Runs a complete agent-environment simulation and generates visualizations.

    This function orchestrates a simulation by stepping an agent through an
    environment for a specified number of steps. It uses JAX for JIT compilation
    to ensure high performance. After the simulation rollout is complete, it passes
    the historical data to a list of provided visualization functions.

    Args:
        random_seed: The master random seed for the simulation to ensure
            reproducibility.
        env_model: The class of the environment to be simulated (e.g., Environment).
        agent_model: The class of the agent to be used (e.g., Agent).
        env_cfg: The configuration object for the environment.
        agent_cfg: The configuration object for the agent.
        visualize: A list of callable functions for visualizing the simulation
            results. Each function will be called with the historical data
            and the environment wrapper.
        num_steps: The total number of steps to run the simulation for.
    """

    # JIT-compile and execute the simulation rollout.
    (
        historical_env_states,
        historical_observations,
        historical_actions,
        historical_actions_all,
        historical_beliefs,
        # historical_agent_observations,
    ) = jax.jit(
        rollout_simulation,
        static_argnums=[3],
    )(
        random_seed, env, agent, num_steps
    )

    # Create an environment wrapper to provide utility functions for visualization.
    env_wrapper = EnvironmentWrapper(env, random_seed)

    # Iterate through and call all provided visualization functions.
    if visualize is not None:
        for v in visualize:
            v(
                historical_env_states=historical_env_states,
                historical_observations=historical_observations,
                historical_actions=historical_actions,
                historical_actions_all=historical_actions_all,
                historical_beliefs=historical_beliefs,
                historical_agent_observations=None,
                env=env_wrapper,
            )

    return (
        historical_env_states,
        historical_observations,
        historical_actions,
        historical_actions_all,
        historical_beliefs,
        None,
        env_wrapper,
    )
