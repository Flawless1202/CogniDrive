import jax.random as jr
import jax.numpy as jnp

from cogni_drive.core.common import KinematicState2D
from cogni_drive.systems.environments.occluded_pedestrian import (
    Environment,
    BaseScript,
)
from cogni_drive.systems.environments.occluded_pedestrian import (
    CruiseAndStopScript,
    FeintAndRetreatScript,
    HesitationScript,
    HiddenAccelerationScript,
)


def generate_random_seeds(seed: int, num: int):
    return jr.randint(
        jr.PRNGKey(seed), shape=(num,), minval=0, maxval=jnp.iinfo(jnp.int32).max
    )


def default_env(script_type: type[BaseScript], **script_kwargs):
    return Environment(
        initial_state=KinematicState2D(
            position=jnp.array([-25.0, 0.0]),
            velocity=jnp.array([10.0, 0.0]),
            acceleration=jnp.array([0.0, 0.0]),
        ),
        ego_width=4.5,
        ego_height=2.0,
        occluder_pos=(0.0, -2.0, 10.0, -6.0),
        dt=0.1,
        script=script_type(
            pedestrian_x_offset=(1.0, 3.0),
            pedestrian_init_velocity=(4.0, 8.0),
            pedestrian_max_velocity=(4.0, 8.0),
            pedestrian_max_acceleration=(4.0, 8.0),
            pedestrian_safe_distance=1.0,
            **script_kwargs,
        ),
    )


def get_test_envs(script: str = "all"):
    env_list = [
        default_env(
            FeintAndRetreatScript,
            trigger_distance_range=(15.0, 25.0),
            retreat_trigger_distance_range=(4.0, 8.0),
            feint_target_y_range=(2.0, 6.0),
        ),
        default_env(
            HiddenAccelerationScript,
            trigger_distance_range=(15.0, 25.0),
            dash_trigger_distance_range=(4.0, 8.0),
            slow_move_velocity_range=(1.5, 4.0),
            slow_move_acceleration_range=(4.0, 8.0),
            target_y_position=6.0,
        ),
        default_env(
            CruiseAndStopScript,
            trigger_distance_range=(15.0, 20.0),
            target_y_position_range=(0.0, 4.0),
            acceleration_noise_std=4.0,
        ),
        default_env(
            HesitationScript,
            trigger_distance_range=(15.0, 25.0),
            hesitation_duration_range=(0.0, 1.0),
            move_duration_range=(1.5, 2.5),
            target_y_position=6.0,
        ),
        default_env(
            CruiseAndStopScript,
            trigger_distance_range=(10.0, 15.0),
            target_y_position_range=(6.0, 6.0),
            acceleration_noise_std=4.0,
        ),
    ]

    random_seeds_list = [
        generate_random_seeds(42, 120),
        generate_random_seeds(142, 120),
        generate_random_seeds(1142, 120),
        generate_random_seeds(11142, 120),
        generate_random_seeds(111142, 120),
    ]

    if script == "all":
        return env_list, random_seeds_list
    elif script == "feint_and_retreat":
        return env_list[0], random_seeds_list[0]
    elif script == "hidden_acceleration":
        return env_list[1], random_seeds_list[1]
    elif script == "stop":
        return env_list[2], random_seeds_list[2]
    elif script == "hesitation":
        return env_list[3], random_seeds_list[3]
    elif script == "sudden_appearance":
        return env_list[4], random_seeds_list[4]
    else:
        raise ValueError(f"Invalid script: {script}")
