"""Indoor geometry, mapped magnetic anomalies, and Rician RF links."""

from dataclasses import dataclass

import numpy as np


C_M_S = 299_792_458.0


@dataclass(frozen=True)
class Wall:
    start: tuple[float, float]
    end: tuple[float, float]
    loss_db: float = 12.0
    thickness_m: float = 0.18
    base_m: float = 0.0
    height_m: float = 2.8

    def __post_init__(self) -> None:
        if np.linalg.norm(np.subtract(self.end, self.start)) == 0:
            raise ValueError("A wall needs two distinct endpoints.")
        if self.loss_db < 0 or min(self.thickness_m, self.height_m) <= 0:
            raise ValueError("Wall thickness and height must be positive and loss nonnegative.")

    def intersects(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Test broadcast link segments against the closed wall footprint or prism."""
        start, end = np.broadcast_arrays(np.asarray(start, float), np.asarray(end, float))
        if start.ndim == 0 or start.shape[-1] not in (2, 3):
            raise ValueError("Wall intersection needs 2D or 3D points.")

        direction = np.subtract(self.end, self.start)
        length = np.linalg.norm(direction)
        along = direction / length
        normal = np.array([-along[1], along[0]])
        origin = start[..., :2] - self.start
        delta = end - start
        half_width = self.thickness_m / 2
        slabs = [
            (origin @ along, delta[..., :2] @ along, 0.0, length),
            (origin @ normal, delta[..., :2] @ normal, -half_width, half_width),
        ]
        if start.shape[-1] == 3:
            slabs.append((start[..., 2], delta[..., 2], self.base_m, self.base_m + self.height_m))

        enter = np.zeros(start.shape[:-1])
        leave = np.ones_like(enter)
        possible = np.ones_like(enter, dtype=bool)
        for offset, velocity, low, high in slabs:
            parallel = np.abs(velocity) < 1e-12
            possible &= ~parallel | ((offset >= low - 1e-12) & (offset <= high + 1e-12))
            safe_velocity = np.where(parallel, 1.0, velocity)
            first = (low - offset) / safe_velocity
            last = (high - offset) / safe_velocity
            enter = np.maximum(enter, np.where(parallel, -np.inf, np.minimum(first, last)))
            leave = np.minimum(leave, np.where(parallel, np.inf, np.maximum(first, last)))
        return possible & (enter <= leave + 1e-12)


@dataclass(frozen=True)
class MagneticAnomaly:
    center_m: tuple[float, ...]
    amplitude_ut: float
    scale_m: float

    def __post_init__(self) -> None:
        if self.scale_m <= 0:
            raise ValueError("Magnetic anomaly scale must be positive.")

    def evaluate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        delta = np.asarray(points, dtype=float) - self.center_m
        scaled = delta / self.scale_m
        value = self.amplitude_ut * np.exp(-0.5 * np.sum(scaled**2, axis=-1))
        return value, -value[..., None] * scaled / self.scale_m


@dataclass(frozen=True)
class Floorplan:
    size_m: tuple[float, ...]
    walls: tuple[Wall, ...] = ()
    anomalies: tuple[MagneticAnomaly, ...] = ()
    background_ut: float = 46.0

    def __post_init__(self) -> None:
        if len(self.size_m) not in (2, 3) or min(self.size_m) <= 0:
            raise ValueError("Floorplan needs two or three positive side lengths.")
        if any(len(anomaly.center_m) != self.dimension for anomaly in self.anomalies):
            raise ValueError("Magnetic anomaly centers must match the floorplan dimension.")

    @property
    def dimension(self) -> int:
        return len(self.size_m)

    def wall_loss(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        start, end = np.broadcast_arrays(self._points(start), self._points(end))
        loss = np.zeros(start.shape[:-1])
        for wall in self.walls:
            loss += wall.loss_db * wall.intersects(start, end)
        return loss

    def contains(self, points: np.ndarray) -> np.ndarray:
        points = self._points(points)
        free = np.all((points >= 0) & (points <= self.size_m), axis=-1)
        for wall in self.walls:
            free &= ~wall.intersects(points, points)
        return free

    def magnetic_field(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the field component along the sensing axis and its gradient in µT/m."""
        points = self._points(points)
        field = np.full(points.shape[:-1], self.background_ut, dtype=float)
        gradient = np.zeros_like(points)
        for anomaly in self.anomalies:
            value, derivative = anomaly.evaluate(points)
            field += value
            gradient += derivative
        return field, gradient

    def _points(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if points.ndim == 0 or points.shape[-1] != self.dimension:
            raise ValueError("Point coordinates must match the floorplan dimension.")
        return points


def cell_grid(floor: Floorplan, spacing_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a regular grid of cell centers and its axis-wise spacing."""
    if spacing_m <= 0:
        raise ValueError("Grid spacing must be positive.")
    divisions = np.ceil(np.asarray(floor.size_m) / spacing_m).astype(int)
    widths = np.asarray(floor.size_m) / divisions
    axes = [(np.arange(count) + 0.5) * width for count, width in zip(divisions, widths)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, floor.dimension), widths


@dataclass(frozen=True)
class LinkState:
    distance_m: np.ndarray
    range_gradient: np.ndarray
    wall_loss_db: np.ndarray
    power_dbm: np.ndarray
    power_gradient: np.ndarray
    rician_k: np.ndarray
    phase_k: np.ndarray
    phase_log_k_gradient: np.ndarray


@dataclass(frozen=True)
class RicianChannel:
    """Flat Rician snapshots with independent proper complex Gaussian diffuse terms."""

    reference_dbm: float = -36.0
    path_exponent: float = 2.15
    minimum_range_m: float = 0.35
    los_k: float = 10.0
    nlos_k: float = 1.6
    noise_floor_dbm: float = -88.0
    rssi_pilots: int = 16
    rssi_readout_std_db: float = 0.8

    def __post_init__(self) -> None:
        if min(self.path_exponent, self.minimum_range_m, self.los_k, self.nlos_k) <= 0:
            raise ValueError("Channel exponent, range floor and K factors must be positive.")
        if self.rssi_pilots < 1 or self.rssi_readout_std_db <= 0:
            raise ValueError("RSSI needs at least one pilot and positive readout noise.")

    def evaluate(self, floor: Floorplan, receivers: np.ndarray, beacons: np.ndarray) -> LinkState:
        """Evaluate every receiver-to-beacon link and its local spatial derivatives."""
        receivers = np.asarray(receivers, dtype=float)[..., None, :]
        beacons = np.asarray(beacons, dtype=float)
        if beacons.ndim != 2:
            raise ValueError("Beacons must have shape (beacon count, dimension).")
        loss = floor.wall_loss(receivers, beacons)
        delta = receivers - beacons
        distance = np.linalg.norm(delta, axis=-1)
        radial = np.divide(
            delta, distance[..., None], out=np.zeros_like(delta), where=distance[..., None] > 0
        )
        effective_range = np.maximum(distance, self.minimum_range_m)
        power = self.reference_dbm - 10 * self.path_exponent * np.log10(effective_range) - loss
        power_slope = np.where(
            distance > self.minimum_range_m,
            -10 * self.path_exponent / (np.log(10) * effective_range),
            0.0,
        )
        power_gradient = power_slope[..., None] * radial
        k_factor = np.where(loss > 0, self.nlos_k, self.los_k)
        noise_ratio = (1 + k_factor) * 10 ** ((self.noise_floor_dbm - power) / 10)
        phase_k = k_factor / (1 + noise_ratio)
        log_k_slope = (np.log(10) / 10) * noise_ratio / (1 + noise_ratio)
        return LinkState(
            distance, radial, loss, power, power_gradient, k_factor, phase_k,
            log_k_slope[..., None] * power_gradient,
        )

    def sample_channel(
        self,
        links: LinkState,
        rng: np.random.Generator,
        *,
        frequency_hz: float = 2.402e9,
        snapshots: int = 1,
        receiver_noise: bool = True,
    ) -> np.ndarray:
        """Sample complex voltage in sqrt(mW), with snapshots on the final axis."""
        if snapshots < 1 or frequency_hz <= 0:
            raise ValueError("Snapshot count and carrier frequency must be positive.")
        diffuse_power = 10 ** (links.power_dbm / 10) / (1 + links.rician_k)
        phase = -2 * np.pi * frequency_hz / C_M_S * links.distance_m
        coherent = np.sqrt(diffuse_power * links.rician_k) * np.exp(1j * phase)
        noise_power = 10 ** (self.noise_floor_dbm / 10) if receiver_noise else 0.0
        shape = coherent.shape + (snapshots,)
        diffuse = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
        return coherent[..., None] + np.sqrt(diffuse_power + noise_power)[..., None] * diffuse

    def rssi_moments(self, links: LinkState) -> tuple[np.ndarray, np.ndarray]:
        """Return the delta-method mean and standard deviation of pilot RSSI in dBm."""
        k_factor = links.rician_k
        relative_variance = (1 + 2 * k_factor) / ((1 + k_factor) ** 2 * self.rssi_pilots)
        scale = 10 / np.log(10)
        mean = links.power_dbm - 0.5 * scale * relative_variance
        variance = scale**2 * relative_variance + self.rssi_readout_std_db**2
        return mean, np.sqrt(variance)

    def sample_rssi(self, links: LinkState, rng: np.random.Generator) -> np.ndarray:
        samples = self.sample_channel(links, rng, snapshots=self.rssi_pilots, receiver_noise=False)
        power = np.mean(np.abs(samples) ** 2, axis=-1)
        return 10 * np.log10(power) + rng.normal(0, self.rssi_readout_std_db, size=power.shape)
