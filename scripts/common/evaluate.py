from functools import partial
from typing import List


from jaxtyping import Int, Array
import jax
import jax.random as jr
import jax.numpy as jnp
from tqdm import tqdm

from cogni_drive.systems.environments.occluded_pedestrian import (
    Environment,
    PedestrianScriptState,
)

from cogni_drive.systems.evaluation.occluded_pedestrian import evaluate_fn
from cogni_drive.tools.run import rollout_simulation


def evaluate_scenarios(
    agent,
    envs: Environment | List[Environment],
    random_seeds_list: Int[Array, "N"] | List[Int[Array, "N"]],
    num_steps: int = 150,
):
    if isinstance(envs, Environment):
        envs = [envs]

    if isinstance(random_seeds_list, Int[Array, "N"]):
        random_seeds_list = [random_seeds_list]

    env_state_list = []
    # observation_list = []
    # action_list = []
    # action_all_list = []
    # agent_belief_list = []

    for env, random_seeds in tqdm(zip(envs, random_seeds_list), total=len(envs)):
        rollout_single_simulation = partial(
            rollout_simulation,
            agent=agent,
            env=env,
            num_steps=num_steps,
        )
        env_state, observation, action, action_all, agent_belief = jax.jit(
            jax.vmap(rollout_single_simulation)
        )(random_seeds)
        script_state = PedestrianScriptState(
            pedestrian_entity=env_state.script_state.pedestrian_entity,
            initial_pedestrian_state=env_state.script_state.initial_pedestrian_state,
            sampled_trigger_distance=env_state.script_state.sampled_trigger_distance,
            sampled_max_acceleration=env_state.script_state.sampled_max_acceleration,
            sampled_max_velocity=env_state.script_state.sampled_max_velocity,
        )
        env_state = env_state.replace(script_state=script_state)
        env_state_list.append(env_state)
        # observation_list.append(observation)
        # action_list.append(action)
        # action_all_list.append(action_all)
        # agent_belief_list.append(agent_belief)

    env_state = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *env_state_list)
    # observation = jax.tree.map(
    #     lambda *xs: jnp.concatenate(xs, axis=0), *observation_list
    # )
    # action = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *action_list)
    # action_all = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *action_all_list)
    # agent_belief = jax.tree.map(
    #     lambda *xs: jnp.concatenate(xs, axis=0), *agent_belief_list
    # )

    # return env_state, observation, action, action_all, agent_belief
    return evaluate_fn(env_state)
