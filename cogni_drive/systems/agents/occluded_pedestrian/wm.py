"""Implements the World Model for the Occluded Pedestrian agent system.

This module provides a concrete implementation of the `WorldModel` blueprint for
the occluded pedestrian task. It implements a full particle filter to track the
agent's belief over the state of a pedestrian, which may or may not be present
and visible.

Key features of this implementation include:
    - A hybrid belief structure (`Belief`) with deterministic parts (ego,
      occluder) and a particle-based distribution for the pedestrian's state.
    - A `transition_model` that propagates particles according to kinematics,
      and a `hypothesis_transition_model` that injects hypothetical maneuvers
      for robust planning.
    - An `observation_model` that predicts observations for each particle,
      including visibility and collision checks.
    - A full `update_belief` cycle implementing a particle filter with predict,
      weigh, and resample steps. This includes advanced techniques like
      systematic resampling and a `_conditionally_reset_particles` helper to
      maintain hypothesis diversity when the pedestrian is not observed.
"""

from __future__ import annotations

from typing import Union, cast, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
from flax.struct import dataclass, field
from jax import vmap
from jaxtyping import Bool, Int, Float, ArrayLike, PRNGKeyArray

from cogni_drive.core.collision import (
    Entity,
    create_static_entity_from_shape,
    do_entities_collide,
)
from cogni_drive.core.common import (
    Acceleration2D,
    BooleanFlag,
    KinematicState2D,
    Position2D,
    Velocity2D,
    Scalar,
)
from cogni_drive.core.geometry import (
    ModelCircle,
    ModelRectangle,
    Polygon,
    is_line_of_sight_clear,
)
from cogni_drive.core.kinematic_models import pointmass_kinematic_model
from cogni_drive.core.kalman_filter import (
    KalmanFilter,
    KalmanFilterParams,
    BeliefState2D,
)
from cogni_drive.interfaces.action import CommandedAcceleration2D
from cogni_drive.blueprints.wms.base import (
    Belief as BaseBelief,
    PredictedObservation as BasePredictedObservation,
    WorldModel as BaseWorldModel,
)
from cogni_drive.systems.agents.occluded_pedestrian.perception import Observation


@dataclass
class BeliefParticles:
    """Represents the particle-based portion of the agent's belief.

    Each field in this PyTree is a JAX array where the first dimension has
    size `num_belief_particles`.

    Attributes:
        pedestrian_belief: The current belief state (mean and covariance) of
            the pedestrian for each particle, managed by a Kalman filter.
        pedestrian_initial_belief: The belief state of the pedestrian at
            t=0 for each particle. This is preserved to maintain hypothesis
            diversity.
        pedestrian_is_present: A boolean flag for each particle, indicating
            whether the pedestrian is hypothesized to exist in that particle.
        maneuver_modes: A mode for each particle, indicating the maneuver of the
            pedestrian. 0 for normal, 1 for accelerating, 2 for decelerating,
            3 for staying still.
        aggression_level: A float for each particle, indicating the aggression
            level of the maneuver. 0 for normal, >0 for more aggressive.
        weights: The weight associated with each particle, representing its
            likelihood.
    """

    pedestrian_belief: BeliefState2D
    pedestrian_initial_belief: BeliefState2D
    pedestrian_is_present: Union[BooleanFlag, Bool[BooleanFlag, "N"]]
    maneuver_modes: Union[Int, Int[ArrayLike, "N"]]
    aggression_level: Union[Scalar, Float[Scalar, "N"]]
    weights: Union[Scalar, Float[Scalar, "N"]]


@dataclass
class Belief(BaseBelief):
    """Represents the full belief state of the agent.

    This belief is composed of a deterministic state for the ego vehicle and
    the static occluder, and a particle-based distribution (`BeliefParticles`)
    for the uncertain state of the pedestrian.

    Attributes:
        ego_kinematics: The deterministic kinematic state of the ego vehicle.
        occluder_shape: The deterministic shape of the occluder.
        kalman_filter_params: Parameters for the Kalman filter used by each
            particle to track the pedestrian's state.
        particles: A particle-based distribution for the pedestrian's state.
    """

    ego_kinematics: KinematicState2D
    occluder_shape: Polygon
    kalman_filter_params: KalmanFilterParams
    particles: BeliefParticles


@dataclass
class PredictedObservationParticles:
    """Represents the particle-based portion of a predicted observation.

    Each field represents a property of a potential observation as predicted
    from a corresponding belief particle.

    Attributes:
        pedestrian_position: The predicted position of the pedestrian.
        is_occlusion_resolved: A flag indicating if the initial uncertainty zone
            of the pedestrian is now fully visible.
        pedestrian_is_present: The hypothesis of whether the pedestrian exists.
        pedestrian_is_visible: The prediction of whether the pedestrian is
            geometrically visible.
        has_conflict: A flag indicating a predicted collision.
        weights: The weights of the corresponding belief particles.
    """

    pedestrian_position: Union[Position2D, Float[Position2D, "N"]]
    is_occlusion_resolved: Union[BooleanFlag, Bool[BooleanFlag, "N"]]
    pedestrian_is_present: Union[BooleanFlag, Bool[BooleanFlag, "N"]]
    pedestrian_is_visible: Union[BooleanFlag, Bool[BooleanFlag, "N"]]
    has_conflict: Union[BooleanFlag, Bool[BooleanFlag, "N"]]
    weights: Union[Scalar, Float[Scalar, "N"]]


@dataclass
class PredictedObservation(BasePredictedObservation):
    """Represents a full predicted observation from the agent's perspective.

    Like the `Belief`, this structure contains deterministic parts and a
    particle-based distribution over the observable parts of the pedestrian state.
    """

    ego_kinematics: KinematicState2D
    occluder_shape: Polygon
    particles: PredictedObservationParticles


@dataclass
class WorldModel(BaseWorldModel):
    """A particle filter world model for the occluded pedestrian environment.

    This class implements the full cycle of a particle filter, including state
    prediction (`transition_model`), observation prediction (`observation_model`),
    and belief update (`update_belief`) via weighting and resampling.

    Attributes:
        initial_belief_ped_present_prob: The prior probability that the
            pedestrian exists in the environment at the start.
        num_belief_particles: The number of particles used to represent the
            belief distribution over the pedestrian's state.
        ego_width: The width of the ego vehicle, used for collision checks.
        ego_height: The height of the ego vehicle, used for collision checks.
        ped_safe_distance: The safety radius around the pedestrian for
            collision checks.
        ped_velocity_max: The maximum typical y-axis velocity of the pedestrian.
        ped_x_offset: The initial x-axis offset of the pedestrian from the
            occluder's edge in the belief model.
        initial_vel_variance: The initial variance for the pedestrian's velocity
            belief, used for initializing the Kalman filter covariance.
        kf_process_noise_std: The standard deviation of the process noise
            (acceleration) for the Kalman filter.
        kf_observation_noise_std: The standard deviation of the observation
            noise for the Kalman filter.
        dt: The simulation time step duration.
    """

    initial_belief_ped_present_prob: float
    num_belief_particles: int = field(pytree_node=False)
    ego_width: float
    ego_height: float
    ped_safe_distance: float
    ped_x_offset: float
    kf_process_noise_std: float
    kf_observation_noise_std: float
    dt: float
    ped_velocity_max: float = 10.0
    maneuver_ped_acceleration_max: float = 8.0
    initial_vel_variance: float = 1000.0
    initial_acc_variance: float = 1000.0
    with_particles_reset: bool = True

    def _is_occlusion_resolved(
        self,
        belief: Belief,
    ) -> tuple[BooleanFlag, BooleanFlag]:
        """Determines visibility and occlusion status for all particles.

        This function performs two key geometric checks for each particle in the
        belief state:
        1.  Current Visibility: It checks if there is a clear line of sight
            from the ego vehicle to the particle's *current* predicted position.
            A particle is considered truly "visible" only if it is geometrically
            in sight and its "is_present" flag is true.
        2.  Occlusion Resolution: It checks if there is a clear line of sight
            to the particle's *initial* (t=0) position. An occlusion is deemed
            "resolved" for a particle if either its initial position or its
            current position is visible. This is a critical concept: if the
            occlusion is resolved and no pedestrian is observed, it provides
            strong evidence against that particle's hypothesis.

        Args:
            belief: The current agent belief state, containing the ego position,
                occluder shape, and particle states.

        Returns:
            A tuple containing two boolean JAX arrays of shape (num_particles,):
                - observed_visibility: A flag for each particle indicating whether
                  it is currently visible.
                - is_occlusion_resolved: A flag for each particle indicating
                  whether the uncertainty about its initial location has been
                  geometrically resolved.
        """
        # Check for a clear line of sight to the current position of each particle.
        is_currently_visible = vmap(is_line_of_sight_clear, in_axes=(None, 0, None))(
            belief.ego_kinematics.position,
            belief.particles.pedestrian_belief.position,
            belief.occluder_shape,
        )

        # A particle corresponds to a truly "visible" observation only if it is
        # both geometrically in sight and represents a "pedestrian is present"
        # hypothesis.
        observed_visibility = (
            is_currently_visible & belief.particles.pedestrian_is_present
        )

        # Check for a clear line of sight to the initial (t=0) position of each
        # particle.
        is_initial_positions_visible = vmap(
            is_line_of_sight_clear, in_axes=(None, 0, None)
        )(
            belief.ego_kinematics.position,
            belief.particles.pedestrian_initial_belief.position,
            belief.occluder_shape,
        )

        # An occlusion is considered "resolved" if the agent can see either
        # where the pedestrian is now or where they were hypothesized to have
        # started. This is key for reasoning about the absence of evidence.
        is_occlusion_resolved = is_currently_visible | is_initial_positions_visible
        return observed_visibility, is_occlusion_resolved

    def observation_model(
        self,
        random_key: PRNGKeyArray | None,
        belief: Belief,
    ) -> PredictedObservation:
        """Generates a distribution of potential observations from a belief state.

        This function acts as the observation model p(o|s). Given a belief state
        (represented by a set of weighted particles `s`), it computes a
        corresponding set of potential observations `o` for each particle.

        Args:
            random_key: A JAX PRNG key. Unused in this deterministic
                implementation but required by the interface.
            belief: The current agent belief state.

        Returns:
            A `PredictedObservation` object containing the distribution of
            potential observations.
        """
        num_belief_particles = belief.particles.weights.shape[0]

        # Step 1: Check visibility for each particle.
        observed_visibility, is_occlusion_resolved = self._is_occlusion_resolved(belief)

        pedestrian_is_present = belief.particles.pedestrian_is_present

        # Step 2: Determine the observed pedestrian position for each particle.
        # The position is valid only if the pedestrian is predicted to be visible.
        # Otherwise, a sentinel value (-inf) is used, which is handled in the
        # likelihood calculation.
        observed_ped_pos = jnp.where(
            observed_visibility[:, None],  # Expand dims for broadcasting
            belief.particles.pedestrian_belief.position,
            jnp.full((num_belief_particles, 2), -jnp.inf),
        )

        # Step 3: Check for conflicts (collisions) for each particle.
        ego_entity = Entity(
            kinematics=belief.ego_kinematics,
            model_shape=ModelRectangle(width=self.ego_width, height=self.ego_height),
        )
        occluder_entity = create_static_entity_from_shape(belief.occluder_shape)

        # Check for a deterministic collision between the ego and the occluder.
        conflict_with_occluder = do_entities_collide(
            ego_entity, occluder_entity, self.dt
        )

        # vmap the collision check across all pedestrian particles.
        ped_model_shape = ModelCircle(radius=self.ped_safe_distance)

        def _check_conflict_with_ped_for_particle(
            ped_kinematics: KinematicState2D,
            ped_is_present: BooleanFlag,
        ) -> BooleanFlag:
            """Checks for conflict with a single pedestrian particle."""
            ped_entity = Entity(kinematics=ped_kinematics, model_shape=ped_model_shape)
            # A conflict is only possible if the pedestrian is hypothesized to exist.
            return jax.lax.cond(
                ped_is_present,
                lambda: do_entities_collide(ego_entity, ped_entity, self.dt),
                lambda: False,
            )

        conflicts_with_ped = vmap(
            _check_conflict_with_ped_for_particle, in_axes=(0, 0)
        )(
            belief.particles.pedestrian_belief.kinematics,
            belief.particles.pedestrian_is_present,
        )

        # The total conflict for a particle is the union of occluder and pedestrian
        # conflicts.
        total_conflicts = conflict_with_occluder | conflicts_with_ped

        # Step 4: Construct the observation object, inheriting particle weights.
        # These weights represent the probability of each hypothesis, p(s), which
        # will be used by the policy evaluator.
        return PredictedObservation(
            ego_kinematics=belief.ego_kinematics,
            occluder_shape=belief.occluder_shape,
            particles=PredictedObservationParticles(
                pedestrian_position=observed_ped_pos,
                pedestrian_is_visible=observed_visibility,
                pedestrian_is_present=pedestrian_is_present,
                is_occlusion_resolved=is_occlusion_resolved,
                has_conflict=total_conflicts,
                # Particle weights are passed through from the belief. This assumes the
                # policy evaluator will use them to weight the expected value of an
                # action. An alternative would be to use uniform weights here.
                weights=belief.particles.weights,
            ),
        )

    def transition_model(
        self,
        random_key: PRNGKeyArray | None,
        belief: Belief,
        action: CommandedAcceleration2D,
    ) -> Belief:
        """Applies the motion model to predict the next belief state.

        This function propagates the agent's belief forward by one time step.
        It updates the ego vehicle's state based on the given action and updates
        each pedestrian particle based on a simple constant-velocity model.

        Args:
            random_key: A JAX PRNG key. Unused in this deterministic
                implementation but required by the interface.
            belief: The current agent belief state.
            action: The commanded acceleration `[ax, ay]` for the ego vehicle.
            cfg: The world model configuration.

        Returns:
            The predicted `Belief` for the next timestep.
        """
        # Step 1: Update the deterministic ego state.
        # The `cast` call is for static type checkers; it has no runtime effect.
        # It clarifies that `CommandedAcceleration2D` can be safely used where
        # an `Acceleration2D` is expected.
        ego_kinematics = pointmass_kinematic_model(
            belief.ego_kinematics, cast(Acceleration2D, action), self.dt
        )

        # Step 2: Update all pedestrian particles in parallel using the Kalman
        # filter's prediction step. This propagates the belief of each particle's
        # state forward in time according to the constant velocity motion model.
        pedestrian_belief = vmap(KalmanFilter.predict, in_axes=(0, None))(
            belief.particles.pedestrian_belief,
            belief.kalman_filter_params,
        )

        # Step 3: Return the new belief with updated states.
        return belief.replace(
            ego_kinematics=ego_kinematics,
            particles=belief.particles.replace(
                pedestrian_belief=pedestrian_belief,
            ),
        )

    def hypothesis_transition_model(
        self,
        random_key: PRNGKeyArray,
        belief: Belief,
        action: CommandedAcceleration2D,
    ) -> Belief:
        """Applies a hypothetical motion model for planning rollouts.

        This transition model is used during planning to explore "what-if"
        scenarios. For particles in a normal maneuver mode (`mode=0`), it uses
        the standard constant-acceleration model. For particles in hypothetical
        modes, it injects specific behaviors:
        -   mode=1: Samples an acceleration towards the maximum possible positive
            velocity, representing a sudden acceleration.
        -   mode=2: Samples an acceleration towards the maximum possible negative
            velocity, representing a sudden deceleration or swerve.
        -   mode=3: Applies a precise deceleration to bring the particle to a
            standstill in the next timestep.

        All hypothetical accelerations are clipped to a maximum absolute value
        defined by `cfg.maneuver_ped_acceleration_max` to ensure physical
        plausibility.

        This allows the planner to generate policies robust to unlikely but
        dangerous pedestrian actions. The logic is implemented efficiently by
        first defining a single-particle update function using `jax.lax.switch`.
        This function determines the correct acceleration for any particle, which
        is then applied to all particles in a single vectorized (`vmap`) call,
        followed by a single vectorized Kalman filter prediction.

        Args:
            random_key: A JAX PRNG key for stochastic acceleration sampling.
            belief: The current agent belief state.
            action: The commanded acceleration for the ego vehicle.

        Returns:
            The predicted `Belief` under the hypothetical transition model.
        """
        # 1. Update the deterministic ego state.
        ego_kinematics = pointmass_kinematic_model(
            belief.ego_kinematics, cast(Acceleration2D, action), self.dt
        )

        # 2. Define the conditional logic for a single particle's acceleration.
        def _get_hypothetical_ay(mode, vy, ay, aggression_level):
            """Selects acceleration logic based on the maneuver mode."""

            direction = jnp.where(jnp.abs(vy) < 1e-3, 1.0, jnp.sign(vy))

            def _clip_ay(unclipped_ay: float) -> float:
                """Helper to clip acceleration to the physically plausible range."""
                return jnp.clip(
                    unclipped_ay,
                    -self.maneuver_ped_acceleration_max,
                    self.maneuver_ped_acceleration_max,
                )

            def normal_case(_vy, _ay, _aggression_level):
                """
                Mode 0: Keep current acceleration, but ensure it respects the
                physical velocity limits of the pedestrian in the next timestep.
                """
                # Calculate the maximum permissible acceleration to not exceed ped_velocity_max
                ay_limit_max = (self.ped_velocity_max - _vy) / self.dt

                # Calculate the minimum permissible acceleration to not exceed -ped_velocity_max
                ay_limit_min = (-self.ped_velocity_max - _vy) / self.dt

                # The new acceleration is the current one, but clipped to the valid range
                # to prevent physically impossible speeds in the next state.
                ay_respecting_limits = jnp.clip(_ay, ay_limit_min, ay_limit_max)

                # return _clip_ay(ay_respecting_limits)
                return ay_respecting_limits
                # vy = jnp.clip(_vy, -self.ped_velocity_max, self.ped_velocity_max)

            def mode_1_case(_vy, _ay, _aggression_level):
                """Mode 1: Sample acceleration towards max velocity."""
                target_vy = _vy + _aggression_level * (
                    direction * self.ped_velocity_max - _vy
                )
                required_ay = (target_vy - _vy) / self.dt
                return required_ay
                # return _clip_ay(required_ay)

            def mode_2_case(_vy, _ay, _aggression_level):
                """Mode 2: Sample acceleration towards min velocity."""
                target_vy = _vy + _aggression_level * (
                    -direction * self.ped_velocity_max - _vy
                )
                required_ay = (target_vy - _vy) / self.dt
                return required_ay
                # return _clip_ay(required_ay)

            def mode_3_case(_vy, _ay, _aggression_level):
                """Mode 3: Decelerate to zero velocity."""
                required_ay = -_vy / self.dt
                return _clip_ay(required_ay)

            # def worst_case(
            #     _vy,
            #     _ay,
            #     _aggression_level,
            #     _ped_y,
            #     _ego_y,
            #     _ped_x,
            #     _ego_x,
            #     _ego_vx,
            #     _ego_vy,
            # ):
            #     dx = _ped_x - _ego_x
            #     tti = jnp.clip(dx / (_ego_vx + 1e-4), 0.0, 5.0)

            #     pred_ego_y = _ego_y + _ego_vy * tti
            #     pred_ped_y_inertial = _ped_y + _vy * tti
            #     miss_distance = pred_ego_y - pred_ped_y_inertial

            #     raw_direction = jnp.tanh(5.0 * miss_distance)

            #     safe_threshold = 4.0
            #     decay_steepness = 0.5
            #     threat_factor = jax.nn.sigmoid(decay_steepness * (dx + safe_threshold))
            #     # threat_factor = 1.0
            #     effective_direction = raw_direction * threat_factor
            #     max_intercept_velocity = effective_direction * self.ped_velocity_max

            #     target_vy = _vy + _aggression_level * (max_intercept_velocity - _vy)

            #     required_ay = (target_vy - _vy) / self.dt

            #     return _clip_ay(required_ay)

            # Use jax.lax.switch to select the appropriate branch.
            return jax.lax.switch(
                mode,
                [normal_case, mode_1_case, mode_2_case, mode_3_case],
                vy,
                ay,
                aggression_level,
            )

        # 3. Vectorize the conditional logic and apply it to all particles.
        particles = belief.particles
        num_particles = particles.weights.shape[0]
        keys = jr.split(random_key, num_particles)

        current_ped_belief = particles.pedestrian_belief
        vy_current = current_ped_belief.velocity[:, 1]
        ay_current = current_ped_belief.acceleration[:, 1]
        aggression_levels = particles.aggression_level

        # ay_hypothetical now contains the correct acceleration for every particle.
        ay_hypothetical = vmap(_get_hypothetical_ay)(
            particles.maneuver_modes, vy_current, ay_current, aggression_levels
        )

        # 4. Predict the next state for all particles in a single batch.
        new_acceleration = current_ped_belief.acceleration.at[:, 1].set(ay_hypothetical)
        belief_for_prediction = current_ped_belief.replace(
            acceleration=new_acceleration
        )
        predicted_ped_belief = vmap(KalmanFilter.predict, in_axes=(0, None))(
            belief_for_prediction, belief.kalman_filter_params
        )

        # 5. Assemble and return the new belief state.
        return belief.replace(
            ego_kinematics=ego_kinematics,
            particles=particles.replace(pedestrian_belief=predicted_ped_belief),
        )

    def update_belief(
        self,
        random_key: PRNGKeyArray,
        prior_belief: Belief,
        action: CommandedAcceleration2D,
        observation: Observation,
    ) -> Belief:
        """Performs a full particle filter update step (predict, weigh, resample).

        This method implements the core logic of the particle filter. It first
        predicts the next state, then calculates the likelihood of the true
        observation given each particle, updates the particle weights, and
        finally resamples the particles if the belief becomes too degenerate.

        Args:
            random_key: A JAX PRNG key, used for the resampling step.
            prior_belief: The belief state at t-1.
            action: The action taken by the agent at t-1.
            observation: The actual observation received from the environment at t.
            cfg: The world model configuration.

        Returns:
            The updated (posterior) belief state at t.
        """
        key_predict, key_obs, key_resample = jr.split(random_key, 3)
        num_particles = prior_belief.particles.weights.shape[0]

        def _calculate_log_likelihood(
            pedestrian_belief_state: BeliefState2D,
            predicted_obs: PredictedObservationParticles,
            true_obs: Observation,
            kalman_filter_params: KalmanFilterParams,
        ) -> Scalar:
            """Calculates log-likelihood of a true observation given one predicted particle.

            This function compares a single predicted observation particle with the
            ground truth observation and computes a log-probability score, p(o|s_i),
            where s_i is the state of the i-th particle.
            """
            log_prob = 0.0

            # If the area where the pedestrian could have initially appeared is now
            # fully visible, the agent can be confident about whether the pedestrian
            # is present or not. A mismatch between the particle's hypothesis and
            # the observation is heavily penalized.
            log_prob += jax.lax.cond(
                predicted_obs.is_occlusion_resolved,
                lambda: jnp.where(
                    jnp.isclose(
                        predicted_obs.pedestrian_is_present, true_obs.pedestrian_visible
                    ),
                    0.0,
                    -1e10,
                ),
                lambda: 0.0,
            )

            # The log probabilities for conflict and position are only meaningful
            # if the pedestrian was actually observed. If not, there's no ground
            # truth to compare against.
            def _likelihood_when_observed():
                """Computes likelihood terms only applicable when ped is visible."""
                # Compare conflict status.
                _log_prob_C = jnp.where(
                    jnp.isclose(predicted_obs.has_conflict, true_obs.conflict_status),
                    0.0,
                    -1e3,  # A small penalty for conflict mismatch.
                )

                _log_prob_pos = KalmanFilter.log_likelihood(
                    pedestrian_belief_state,
                    true_obs.pedestrian_position,
                    kalman_filter_params,
                )

                return _log_prob_C + _log_prob_pos

            log_prob += jax.lax.cond(
                true_obs.pedestrian_visible,
                _likelihood_when_observed,
                lambda: 0.0,  # No position/conflict update if not seen.
            )

            return log_prob

        def _resample_particles(key: PRNGKeyArray, current_belief: Belief) -> Belief:
            """Performs systematic resampling of particles.

            This function is called when the effective sample size drops,
            indicating particle degeneracy. It implements a low-variance
            systematic resampling algorithm to focus the belief on more likely
            states.

            A crucial feature is the preservation of the original `t=0` initial
            kinematics to maintain long-term hypothesis diversity.

            Args:
                key: JAX PRNG key for resampling.
                current_belief: The agent's current belief (particles and weights).

            Returns:
                A new `Belief` with resampled particles and uniform weights.
            """
            N = num_particles
            # Generate N ordered uniform random numbers for systematic resampling.
            u = (jr.uniform(key, shape=(1,)) + jnp.arange(N, dtype=jnp.float32)) / N

            # Calculate cumulative sum of weights
            cum_weights = jnp.cumsum(current_belief.particles.weights)

            # Find indices for resampling.
            indices = jnp.searchsorted(cum_weights, u)
            indices = jnp.clip(indices, 0, N - 1)

            resampled_particles = jax.tree.map(
                lambda x: x[indices],
                current_belief.particles,
            )

            # To maintain long-term hypothesis diversity, the `pedestrian_initial_belief`
            # field is intentionally not updated by the resampling. While other particle
            # attributes are resampled to focus the belief on more likely current
            # states, the original, diverse set of t=0 hypotheses is preserved.
            # This prevents belief collapse if the agent needs to reset its kinematic
            # hypotheses after a period of not observing the pedestrian.
            resampled_particles = resampled_particles.replace(
                pedestrian_initial_belief=current_belief.particles.pedestrian_initial_belief,
                weights=jnp.ones((N,)) / N,
            )

            return current_belief.replace(particles=resampled_particles)

        # Step 1: Predict (propagate particles forward based on motion model).
        predicted_belief = self.transition_model(key_predict, prior_belief, action)

        # When the pedestrian is not observed, selectively reset particles whose
        # initial positions are still occluded. This prevents belief collapse
        # from runaway prediction uncertainty while preserving information from
        # particles in now-visible areas (which will be down-weighted later).
        predicted_belief = jax.lax.cond(
            self.with_particles_reset,
            lambda: self._conditionally_reset_particles(predicted_belief, observation),
            lambda: predicted_belief,
        )
        # predicted_belief = self._conditionally_reset_particles(
        #     predicted_belief, observation, cfg=cfg
        # )

        # Step 2: Generate predicted observations from the new belief.
        predicted_observation = self.observation_model(key_obs, predicted_belief)

        # Step 3: Weigh (calculate likelihood for each particle).
        log_likelihoods = vmap(_calculate_log_likelihood, in_axes=(0, 0, None, None))(
            predicted_belief.particles.pedestrian_belief,
            predicted_observation.particles,
            observation,
            predicted_belief.kalman_filter_params,
        )

        # Step 4: Update belief weights in log space for numerical stability.
        log_weights = jnp.log(prior_belief.particles.weights + 1e-9) + log_likelihoods
        log_weights_normalized = log_weights - jax.scipy.special.logsumexp(log_weights)
        new_weights = jnp.exp(log_weights_normalized)

        # Step 5: Update the Kalman filter state for each particle if the
        # pedestrian was observed.
        pedestrian_belief = jax.lax.cond(
            observation.pedestrian_visible,
            lambda: vmap(KalmanFilter.update, in_axes=(0, None, None))(
                predicted_belief.particles.pedestrian_belief,
                observation.pedestrian_position,
                predicted_belief.kalman_filter_params,
            ),
            lambda: predicted_belief.particles.pedestrian_belief,
        )

        posterior_belief = predicted_belief.replace(
            particles=predicted_belief.particles.replace(
                pedestrian_belief=pedestrian_belief, weights=new_weights
            )
        )

        # Step 6: Resample if effective sample size is too low.
        ess = 1 / jnp.sum(new_weights**2)
        posterior_belief = jax.lax.cond(
            ess < num_particles / 2,
            lambda: _resample_particles(key_resample, posterior_belief),
            lambda: posterior_belief,
        )

        return posterior_belief

    def _conditionally_reset_particles(
        self, predicted_belief: Belief, observation: Observation
    ) -> Belief:
        """Resets particles whose initial positions are still occluded.

        This function is called when the pedestrian is not globally observed. It
        implements a selective reset mechanism to maintain belief diversity and
        prevent state drift for particles that remain in occluded areas.

        The logic is as follows:
        -   If a particle's initial occlusion zone is now visible (`is_occlusion_resolved`),
            its predicted state is kept. The subsequent weighting step will handle
            the negative evidence of not seeing a pedestrian there.
        -   If a particle's initial occlusion zone is still not visible, its state
            is reset to its t=0 initial belief. This prevents the particle from
            drifting to an unrealistic state due to accumulated prediction noise
            in the absence of observational updates.

        Args:
            predicted_belief: The belief state after the prediction step.
            observation: The actual observation from the environment.

        Returns:
            A new belief state where particles in still-occluded regions have
            been reset to their initial states.
        """

        def _get_reset_pedestrian_belief(
            p_belief: BeliefParticles, o_is_occlusion_resolved: BooleanFlag
        ) -> BeliefState2D:
            """Decides whether to keep the predicted belief or reset to the initial."""
            return jax.lax.cond(
                o_is_occlusion_resolved,
                lambda: p_belief.pedestrian_belief,  # Keep predicted state
                lambda: p_belief.pedestrian_initial_belief,  # Reset to initial state
            )

        # Determine for each particle if its initial occlusion zone is resolved.
        _, is_occlusion_resolved = self._is_occlusion_resolved(predicted_belief)

        # Conditionally determine the new pedestrian belief state for all particles.
        # If the pedestrian was actually seen, no reset is necessary.
        # If not seen, apply the selective reset logic on a per-particle basis.
        new_pedestrian_belief = jax.lax.cond(
            observation.pedestrian_visible,
            lambda: predicted_belief.particles.pedestrian_belief,
            lambda: vmap(_get_reset_pedestrian_belief, in_axes=(0, 0))(
                predicted_belief.particles, is_occlusion_resolved
            ),
        )

        # Return the belief with the potentially updated particle states.
        return predicted_belief.replace(
            particles=predicted_belief.particles.replace(
                pedestrian_belief=new_pedestrian_belief
            )
        )

    def initialize_belief(
        self, random_key: PRNGKeyArray, init_observation: Observation
    ) -> Belief:
        """Initializes the agent's belief state from an initial observation.

        This method creates the initial particle cloud. It samples pedestrian
        positions near the occluder, initializes their velocities, and samples
        their existence based on a prior probability.

        Args:
            random_key: A JAX PRNG key for stochastic initialization.
            init_observation: The first observation from the environment.

        Returns:
            The initial `Belief` state.
        """

        N = self.num_belief_particles
        position_key, velocity_key, present_key = jr.split(random_key, 3)

        # Step 1: Initialize pedestrian position particles near the occluder.
        pedestrian_positions, x_offset_std, y_offset_std = (
            self._get_pedestrian_init_positions_from_occluder(
                position_key, init_observation.occluder_shape
            )
        )

        # Step 2: Initialize pedestrian velocity particles.
        pedestrian_velocities = self._get_pedestrian_init_velocities(velocity_key)

        # Step 3: Assemble full kinematic state for each particle.

        pedestrian_belief = BeliefState2D(
            position=pedestrian_positions,
            velocity=pedestrian_velocities,
            acceleration=jnp.zeros((N, 2)),
            covariance=jnp.broadcast_to(
                jnp.diag(
                    jnp.array(
                        [
                            x_offset_std**2,
                            y_offset_std**2,
                            self.initial_vel_variance,
                            self.initial_vel_variance,
                            self.initial_acc_variance,
                            self.initial_acc_variance,
                        ]
                    )
                ),
                (N, 6, 6),
            ),
        )
        pedestrian_initial_belief = pedestrian_belief

        # Step 4: Initialize pedestrian existence belief.
        pedestrian_is_present = jr.bernoulli(
            present_key, self.initial_belief_ped_present_prob, (N,)
        )

        # Step 5: Assemble the full belief object with uniform weights.
        # The initial kinematics are stored separately to preserve hypothesis diversity.
        kalman_filter_params = KalmanFilter.create_constant_acceleration_params(
            self.kf_process_noise_std, self.kf_observation_noise_std, self.dt
        )
        return Belief(
            ego_kinematics=init_observation.ego_kinematics,
            occluder_shape=init_observation.occluder_shape,
            kalman_filter_params=kalman_filter_params,
            particles=BeliefParticles(
                pedestrian_belief=pedestrian_belief,
                pedestrian_initial_belief=pedestrian_initial_belief,
                pedestrian_is_present=pedestrian_is_present,
                # initially, all particles are in normal maneuver mode.
                maneuver_modes=jnp.zeros(N, dtype=jnp.int32),
                aggression_level=jnp.zeros(N),
                weights=jnp.ones(N) / N,
            ),
        )

    def _get_pedestrian_init_velocities(self, random_key: PRNGKeyArray) -> Velocity2D:
        """Samples initial y-velocities for pedestrian particles.

        Velocities are sampled from a uniform distribution between a minimum value
        and a configured maximum. The x-velocity is assumed to be zero.

        Args:
            random_key: A JAX PRNG key for random number generation.

        Returns:
            A JAX array of shape `(num_particles, 2)` representing the
            sampled initial (vx, vy) velocities.
        """
        N = self.num_belief_particles
        pedestrian_vy = jr.uniform(
            random_key, shape=(N, 1), minval=1.0, maxval=self.ped_velocity_max
        )
        pedestrian_vx = jnp.zeros((N, 1))
        pedestrian_velocities = jnp.concatenate([pedestrian_vx, pedestrian_vy], axis=1)
        return pedestrian_velocities

    def _get_pedestrian_init_positions_from_occluder(
        self, random_key: PRNGKeyArray, occluder_shape: Polygon
    ) -> Tuple[Position2D, float, float]:
        """Generates initial belief positions for a pedestrian near an occluder.

        This method samples positions assuming the pedestrian will likely appear
        from behind the occluder. Positions are centered vertically on the
        occluder's right edge, with Gaussian noise applied to create a particle
        cloud representing the initial belief.

        Args:
            random_key: A JAX PRNG key for random number generation.
            occluder_shape: A polygon representing the occluder's shape.

        Returns:
            A tuple containing:
                - A JAX array of shape `(num_particles, 2)` representing the
                  sampled initial (x, y) positions.
                - The standard deviation used for sampling the x-positions.
                - The standard deviation used for sampling the y-positions.
        """
        N = self.num_belief_particles
        _, y1, x2, y2 = occluder_shape.bounding_box

        # Base position is centered vertically on the occluder's right edge.
        base_pos = jnp.array([[x2 + self.ped_x_offset, (y1 + y2) / 2.0]])

        # Define standard deviations for the position offsets.
        x_offset_std = self.ped_x_offset / 3.0
        y_offset_std = jnp.abs(y2 - y1) / 6.0  # y variance proportional to height.
        stds = jnp.array([[x_offset_std, y_offset_std]])

        # Generate and apply random offsets.
        offsets = jr.normal(random_key, shape=(N, 2)) * stds
        pos = base_pos + offsets

        # Clip positions to be physically plausible (not emerging from inside the occluder).
        return (
            jnp.clip(
                pos,
                min=jnp.array([[x2, -jnp.inf]]),
                max=jnp.array([[jnp.inf, y1]]),
            ),
            x_offset_std,
            y_offset_std,
        )
