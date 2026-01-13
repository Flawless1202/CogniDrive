from cogni_drive.systems.agents.occluded_pedestrian.agent import Agent
from cogni_drive.systems.agents.occluded_pedestrian.wm import WorldModel
from cogni_drive.systems.agents.occluded_pedestrian.evaluator import (
    PolicyEvaluator,
    Preference,
)
from cogni_drive.systems.agents.occluded_pedestrian.perception import (
    PerceptionModel,
)
from cogni_drive.systems.agents.occluded_pedestrian.planner import Planner


def default_agent(
    initial_belief_ped_present_prob: float = 0.4, maneuver_abnormal_prob: float = 0.3
) -> Agent:
    return Agent(
        world_model=WorldModel(
            initial_belief_ped_present_prob=initial_belief_ped_present_prob,
            num_belief_particles=100,
            ego_width=5.0,  # To ensure a safe distance, the width is set longer than the actual size
            ego_height=3.0,  # To ensure a safe distance, the height is set longer than the actual size
            ped_safe_distance=1.0,
            ped_velocity_max=8.0,
            maneuver_ped_acceleration_max=8.0,
            ped_x_offset=2.0,
            kf_process_noise_std=2.0,
            kf_observation_noise_std=0.01,
            dt=0.1,
        ),
        planner=Planner(
            num_planning_particles=100,
            planning_horizon=40,
            cem_planning_iterations=8,
            num_policy_samples=100,
            cem_planning_elite_fraction=0.2,
            prior_mean=(0.0, 0.0),
            prior_std=(5.0, 5.0),
            cem_smoothing_factor=1.0,
            cem_min_policy_std=0.1,
            maneuver_abnormal_prob=maneuver_abnormal_prob,
            temperature=5.0,
        ),
        evaluator=PolicyEvaluator(epistemic_weight=1.0, discount_factor=0.95),
        preference=Preference(
            y_mean=0.0,
            y_std=1.0,
            vx_mean=10.0,
            vx_std=1.0,
            vy_mean=0.0,
            vy_std=1.0,
            ax_mean=0.0,
            ax_std=1.0,
            ay_mean=0.0,
            ay_std=1.0,
        ),
        perception_model=PerceptionModel(),
    )
