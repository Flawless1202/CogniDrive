import jax
import jax.numpy as jnp
import numpy as np
from chex import Array, dataclass
from typing import Dict
from cogni_drive.systems.environments.occluded_pedestrian import EnvironmentState


@dataclass
class Metric:
    """Stores a metric's mean and standard error."""

    mean: Array
    se: Array


@dataclass
class EvaluationMetrics:
    pass_rate: Metric
    collision_rate: Metric
    average_pass_time: Metric
    average_min_distance: Metric
    average_jerk: Metric
    average_min_ttc: Metric


def calculate_ttc(
    rel_pos: Array, rel_vel: Array, ego_radius: float, ped_radius: float
) -> Array:
    """Calculates Time-to-Collision (TTC) for a single time step."""
    v_rel_dot_v_rel = jnp.sum(rel_vel**2, axis=-1)
    p_rel_dot_v_rel = jnp.sum(rel_pos * rel_vel, axis=-1)

    # Time to closest point of approach
    t_cpa = -p_rel_dot_v_rel / (v_rel_dot_v_rel + 1e-6)

    # Distance squared at CPA
    dist_sq_at_cpa = jnp.sum(rel_pos**2, axis=-1) - t_cpa**2 * v_rel_dot_v_rel

    sum_radii = ego_radius + ped_radius
    collides = dist_sq_at_cpa < sum_radii**2

    # TTC is valid only if t_cpa is positive and a collision is predicted
    ttc = jnp.where(
        (t_cpa > 0) & collides,
        t_cpa,
        jnp.inf,
    )
    return ttc


def evaluate_fn(state: EnvironmentState, dt: float = 0.1) -> Dict:
    """
    Evaluates simulation outcomes, providing both overall metrics and
    metrics grouped by initial pedestrian state parameters.

    Args:
        state: A batch of environment states over a trajectory.
        dt: Time step duration.

    Returns:
        A dictionary containing evaluation metrics. It includes an "overall"
        key for aggregated metrics, and additional keys for metrics grouped
        by each parameter of the initial pedestrian state (e.g., "by_velocity").
    """
    # --- 1. Pre-calculate per-trajectory results ---
    # These are calculated once and reused for all groupings.
    achieved_goal = jnp.any(state.is_achieved, axis=1)
    had_conflict = jnp.any(state.is_conflict, axis=1)
    successful_pass = achieved_goal & (~had_conflict)

    first_achieved_indices = jnp.argmax(state.is_achieved, axis=1)
    pass_times = first_achieved_indices * dt

    ego_pos = state.ego_entity.kinematics.position
    ped_pos = state.script_state.pedestrian_entity.kinematics.position
    distances = jnp.linalg.norm(ego_pos - ped_pos, axis=-1)
    min_distances = jnp.min(distances, axis=1)

    ego_vel = state.ego_entity.kinematics.velocity
    ego_accel = jnp.diff(ego_vel, axis=1, append=ego_vel[:, -1:, :]) / dt
    ego_jerk = jnp.diff(ego_accel, axis=1, append=ego_accel[:, -1:, :]) / dt
    jerk_magnitude = jnp.linalg.norm(ego_jerk, axis=-1)
    rms_jerk = jnp.sqrt(jnp.mean(jerk_magnitude**2, axis=1))

    # --- Time to Collision (TTC) ---
    rel_pos = ego_pos - ped_pos
    rel_vel = (
        state.ego_entity.kinematics.velocity
        - state.script_state.pedestrian_entity.kinematics.velocity
    )
    ego_radius = state.ego_entity.model_shape.width / 2.0
    ped_radius = 0.3
    ttc_calculator = jax.vmap(calculate_ttc, in_axes=(1, 1, 1, None), out_axes=1)
    ttc_over_time = ttc_calculator(rel_pos, rel_vel, ego_radius, ped_radius)
    min_ttc = jnp.min(ttc_over_time, axis=1)

    # --- 2. Helper function to compute metrics for a subset ---
    def compute_metrics_for_mask(mask: Array) -> EvaluationMetrics:
        """Computes all metrics for a given subset of the batch."""

        def safe_binary_metric(data: Array, where_mask: Array) -> Metric:
            """Calculates mean and SE for a binary variable."""
            N = jnp.sum(where_mask)
            # Use nanmean to handle cases where the mask is all False.
            p = jnp.nanmean(jnp.where(where_mask, data.astype(jnp.float32), jnp.nan))
            se = jnp.where(N > 0, jnp.sqrt(p * (1 - p)) / jnp.sqrt(N), jnp.nan)
            return Metric(mean=p, se=se)

        def safe_continuous_metric(data: Array, where_mask: Array) -> Metric:
            """Calculates mean and SE for a continuous variable."""
            N = jnp.sum(where_mask)
            # Use nanmean/nanstd to handle cases where the mask is all False.
            masked_data = jnp.where(where_mask, data, jnp.nan)
            mean = jnp.nanmean(masked_data)
            std = jnp.nanstd(masked_data)
            se = jnp.where(N > 0, std / jnp.sqrt(N), jnp.nan)
            return Metric(mean=mean, se=se)

        pass_rate = safe_binary_metric(successful_pass, where_mask=mask)
        collision_rate = safe_binary_metric(had_conflict, where_mask=mask)
        average_pass_time = safe_continuous_metric(
            pass_times, where_mask=(successful_pass & mask)
        )
        average_min_distance = safe_continuous_metric(
            min_distances, where_mask=(successful_pass & mask)
        )
        average_jerk = safe_continuous_metric(
            rms_jerk, where_mask=(successful_pass & mask)
        )

        # Use a finite horizon for TTC to avoid NaNs when behavior is perfectly safe (TTC = inf).
        ttc_horizon = 10.0
        min_ttc_clipped = jnp.where(jnp.isinf(min_ttc), ttc_horizon, min_ttc)
        min_ttc_clipped = jnp.minimum(min_ttc_clipped, ttc_horizon)

        average_min_ttc = safe_continuous_metric(
            min_ttc_clipped, where_mask=(successful_pass & mask)
        )

        return EvaluationMetrics(
            pass_rate=pass_rate,
            collision_rate=collision_rate,
            average_pass_time=average_pass_time,
            average_min_distance=average_min_distance,
            average_jerk=average_jerk,
            average_min_ttc=average_min_ttc,
        )

    # --- 3. Calculate metrics for all groups ---
    results = {}

    # Overall metrics
    all_mask = jnp.ones_like(achieved_goal, dtype=bool)
    results["overall"] = compute_metrics_for_mask(all_mask)

    # Group by initial pedestrian state attributes
    initial_state = state.script_state.initial_pedestrian_state

    # Attributes to group by, mapping a name to the data array
    grouping_attributes = {
        "velocity": initial_state.velocity,
        "startup_distance": state.script_state.sampled_trigger_distance,
        # "target_y_position": initial_state.sampled_target_y_position,
        "max_acceleration": state.script_state.sampled_max_acceleration,
    }

    # Group by continuous float variables with an interval of 1.0
    for name, values in grouping_attributes.items():
        results[f"by_{name}"] = {}
        # The initial state is constant across the trajectory, so we take the first time step.
        values_per_episode = values[:, 0]
        min_val = jnp.floor(jnp.min(values_per_episode))
        max_val = jnp.ceil(jnp.max(values_per_episode))

        interval = 5.0 if name == "startup_distance" else 1.0

        for bin_start in np.arange(min_val, max_val, interval):
            bin_end = bin_start + interval
            mask = (values_per_episode >= bin_start) & (values_per_episode < bin_end)

            if jnp.any(mask):
                metrics = compute_metrics_for_mask(mask)
                bin_name = f"[{bin_start:.1f}, {bin_end:.1f})"
                results[f"by_{name}"][bin_name] = metrics

    return results
