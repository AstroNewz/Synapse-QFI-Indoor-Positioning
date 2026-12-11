"""RSSI trilateration, a constant-velocity EKF, and phase particle tracking."""

from dataclasses import dataclass

import numpy as np

from .environment import Floorplan, LinkState, RicianChannel, cell_grid
from .fisher_bounds import quantum_fim
from .quantum_sensor import EquatorialReadout, QuantumProbe


@dataclass(frozen=True)
class RadioMap:
    floor: Floorplan
    channel: RicianChannel
    beacons_m: np.ndarray

    def links(self, points: np.ndarray) -> LinkState:
        return self.channel.evaluate(self.floor, points, self.beacons_m)

    def rssi_log_likelihood(self, links: LinkState, rssi_dbm: np.ndarray) -> np.ndarray:
        predicted, deviation = self.channel.rssi_moments(links)
        return -np.sum(0.5 * ((rssi_dbm - predicted) / deviation) ** 2 + np.log(deviation), axis=-1)


def rssi_trilateration(model: RadioMap, rssi_dbm: np.ndarray) -> np.ndarray:
    """Solve independent weighted range fits with map-based RSSI initialization."""
    observed = np.asarray(rssi_dbm, dtype=float)
    grid, _ = cell_grid(model.floor, 0.35)
    grid = grid[model.floor.contains(grid)]
    seeds = np.argmax(model.rssi_log_likelihood(model.links(grid), observed[..., None, :]), axis=-1)
    estimate = grid[np.atleast_1d(seeds)].copy()
    for index, readings in enumerate(np.atleast_2d(observed)):
        estimate[index] = _refine_ranges(model, estimate[index], readings)
    return estimate[0] if observed.ndim == 1 else estimate


def _refine_ranges(model: RadioMap, position: np.ndarray, rssi_dbm: np.ndarray) -> np.ndarray:
    channel = model.channel
    for _ in range(8):
        links = model.links(position)
        predicted, deviation = channel.rssi_moments(links)
        distances = np.maximum(links.distance_m, channel.minimum_range_m)
        distances_from_rssi = distances * 10 ** ((predicted - rssi_dbm) / (10 * channel.path_exponent))
        range_std = (np.log(10) / (10 * channel.path_exponent)) * distances * deviation
        gradient = links.range_gradient * (links.distance_m > channel.minimum_range_m)[..., None]
        delta, *_ = np.linalg.lstsq(
            gradient / range_std[:, None], (distances_from_rssi - distances) / range_std, rcond=None,
        )
        if np.linalg.norm(delta) < 1e-5:
            break

        base_score = model.rssi_log_likelihood(links, rssi_dbm)
        candidates = np.clip(
            position + np.array([1.0, 0.5, 0.25, 0.125])[:, None] * delta, 0, model.floor.size_m,
        )
        scores = model.rssi_log_likelihood(model.links(candidates), rssi_dbm)
        improved = model.floor.contains(candidates) & (scores > base_score)
        if not np.any(improved):
            break
        position = candidates[np.argmax(improved)]
    return position


def rssi_ekf(
    model: RadioMap,
    rssi_dbm: np.ndarray,
    dt_s: float,
    initial_position_m: np.ndarray | None = None,
    acceleration_density: float = 0.8,
) -> np.ndarray:
    """Track [position, velocity] using the mapped RSSI observation and its Jacobian."""
    if dt_s <= 0 or acceleration_density <= 0 or len(rssi_dbm) == 0:
        raise ValueError("EKF needs observations, positive time step and acceleration density.")
    dimension = model.floor.dimension
    eye = np.eye(dimension)
    zeros = np.zeros_like(eye)
    transition = np.block([[eye, dt_s * eye], [zeros, eye]])
    process_cov = acceleration_density * np.kron(
        np.array([[dt_s**3 / 3, dt_s**2 / 2], [dt_s**2 / 2, dt_s]]), eye,
    )
    identity = np.eye(2 * dimension)
    initial = (
        rssi_trilateration(model, rssi_dbm[0]) if initial_position_m is None else initial_position_m
    )
    state = np.concatenate((initial, np.zeros(dimension)))
    covariance = np.diag(np.repeat([0.75**2, 1.0], dimension))
    positions = np.empty((len(rssi_dbm), dimension))
    positions[0] = initial
    for index, readings in enumerate(rssi_dbm[1:], start=1):
        state = transition @ state
        state[:dimension] = np.clip(state[:dimension], 0, model.floor.size_m)
        covariance = transition @ covariance @ transition.T + process_cov

        links = model.links(state[:dimension])
        predicted, deviation = model.channel.rssi_moments(links)
        observation = np.column_stack((links.power_gradient, np.zeros_like(links.power_gradient)))
        noise = np.diag(deviation**2)
        cross = covariance @ observation.T
        innovation_cov = observation @ cross + noise
        gain = np.linalg.solve(innovation_cov, cross.T).T
        gate = 3 * np.sqrt(np.diag(innovation_cov))
        state += gain @ np.clip(readings - predicted, -gate, gate)
        state[:dimension] = np.clip(state[:dimension], 0, model.floor.size_m)
        residual = identity - gain @ observation
        covariance = residual @ covariance @ residual.T + gain @ noise @ gain.T
        positions[index] = state[:dimension]
    return positions


def _weights(log_likelihood: np.ndarray) -> np.ndarray:
    weights = np.exp(log_likelihood - np.max(log_likelihood))
    return weights / np.sum(weights)


def _systematic(weights: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1
    return np.searchsorted(cumulative, (rng.random() + np.arange(size)) / size, side="right")


@dataclass(frozen=True)
class PhaseBayesTracker:
    model: RadioMap
    probe: QuantumProbe
    readout: EquatorialReadout
    particles: int = 768
    position_diffusion: float = 0.08
    velocity_diffusion: float = 0.42

    def __post_init__(self) -> None:
        if self.particles < 16 or min(self.position_diffusion, self.velocity_diffusion) <= 0:
            raise ValueError("The phase tracker needs at least 16 particles and positive diffusion.")

    def _log_likelihood(
        self, points: np.ndarray, rssi: np.ndarray, counts: np.ndarray, *, beat_only: bool = False
    ) -> np.ndarray:
        model = self.model
        links = model.links(points)
        response = self.probe.response(model.floor, points, links)
        if beat_only:
            response = response.beat_only()
            counts = counts[..., -1:, :]
        score = self.readout.log_likelihood(response, counts) + model.rssi_log_likelihood(links, rssi)
        return np.where(model.floor.contains(points), score, -np.inf)

    def _initialize(
        self, rssi: np.ndarray, counts: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        floor = self.model.floor
        # Resolve narrow wall shadows while keeping the volumetric search affordable.
        spacing, keep = (0.06, 180) if floor.dimension == 2 else (0.12, 72)
        grid, widths = cell_grid(floor, spacing)
        grid = grid[floor.contains(grid)]
        if not len(grid):
            raise ValueError("The phase initialization grid has no free cells.")
        coarse_score = self._grid_scores(grid, rssi, counts, beat_only=True)
        centers = grid[np.argsort(-coarse_score, kind="stable")[:keep]]
        axes = [(np.arange(9) - 4) * width / 9 for width in widths]
        offsets = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, floor.dimension)
        points = (centers[:, None, :] + offsets).reshape(-1, floor.dimension)
        weights = _weights(self._grid_scores(points, rssi, counts))
        positions = points[_systematic(weights, self.particles, rng)]
        velocities = rng.normal(0, 0.65, size=positions.shape)
        return np.column_stack((positions, velocities)), weights @ points

    def _grid_scores(
        self, points: np.ndarray, rssi: np.ndarray, counts: np.ndarray, *, beat_only: bool = False
    ) -> np.ndarray:
        return np.concatenate([
            self._log_likelihood(points[start:start + 4096], rssi, counts, beat_only=beat_only)
            for start in range(0, len(points), 4096)
        ])

    def track(
        self,
        rssi_dbm: np.ndarray,
        phase_counts: np.ndarray,
        dt_s: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Filter RSSI and binomial outcomes with tempered resampling and QFI proposals."""
        if dt_s <= 0 or len(rssi_dbm) == 0 or len(rssi_dbm) != len(phase_counts):
            raise ValueError("Phase tracking needs aligned observations and a positive time step.")
        dimension = self.model.floor.dimension
        states, initial = self._initialize(rssi_dbm[0], phase_counts[0], rng)
        positions = np.empty((len(rssi_dbm), dimension))
        positions[0] = initial
        deviation = np.sqrt(dt_s) * np.repeat(
            [self.position_diffusion, self.velocity_diffusion], dimension,
        )
        for index, (rssi, counts) in enumerate(zip(rssi_dbm[1:], phase_counts[1:]), start=1):
            prior_mean = states.copy()
            prior_mean[:, :dimension] += dt_s * states[:, dimension:]
            states = prior_mean + rng.normal(size=states.shape) * deviation
            log_likelihood = self._log_likelihood(states[:, :dimension], rssi, counts)
            if not np.any(np.isfinite(log_likelihood)):
                states, positions[index] = self._initialize(rssi, counts, rng)
                continue
            states = self._update(prior_mean, states, deviation, log_likelihood, rssi, counts, rng)
            positions[index] = np.mean(states[:, :dimension], axis=0)
        return positions

    def _update(
        self,
        prior_mean: np.ndarray,
        states: np.ndarray,
        deviation: np.ndarray,
        log_likelihood: np.ndarray,
        rssi: np.ndarray,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        floor = self.model.floor
        dimension = floor.dimension
        center = np.clip(np.mean(prior_mean[:, :dimension], axis=0), 0, floor.size_m)
        response = self.probe.response(floor, center, self.model.links(center))
        information = quantum_fim(response, self.readout.preparations)
        position_precision = np.diag(deviation[:dimension] ** -2)

        previous = 0.0
        for temperature in (0.35, 1.0):
            keep = _systematic(_weights((temperature - previous) * log_likelihood), self.particles, rng)
            states, prior_mean, log_likelihood = states[keep], prior_mean[keep], log_likelihood[keep]
            root = np.linalg.cholesky(np.linalg.inv(position_precision + temperature * information))
            for _ in range(2):
                step = rng.normal(size=states.shape)
                broad = rng.random(self.particles) < 0.2
                delta = step * deviation
                delta[~broad, :dimension] = 1.7 * (step[~broad, :dimension] @ root.T)
                proposed = states + delta
                proposed_score = self._log_likelihood(proposed[:, :dimension], rssi, counts)
                log_prior_ratio = -0.5 * np.sum(
                    ((proposed - prior_mean) / deviation) ** 2
                    - ((states - prior_mean) / deviation) ** 2, axis=1,
                )
                accept = np.log(rng.random(self.particles)) < (
                    temperature * (proposed_score - log_likelihood) + log_prior_ratio
                )
                states[accept] = proposed[accept]
                log_likelihood[accept] = proposed_score[accept]
            previous = temperature
        return states
