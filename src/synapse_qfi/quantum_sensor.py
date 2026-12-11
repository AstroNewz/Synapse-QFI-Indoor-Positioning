"""Dephased RF and Larmor probes and their equatorial readout."""

from dataclasses import dataclass

import numpy as np
from scipy.special import i0e, i1e, xlog1py, xlogy

from .environment import C_M_S, Floorplan, LinkState


@dataclass(frozen=True)
class ProbeResponse:
    phase: np.ndarray
    visibility: np.ndarray
    phase_gradient: np.ndarray
    visibility_gradient: np.ndarray

    def beat_only(self) -> "ProbeResponse":
        return ProbeResponse(
            self.phase[..., -1:], self.visibility[..., -1:],
            self.phase_gradient[..., -1:, :], self.visibility_gradient[..., -1:, :],
        )


def rician_visibility(k_factor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First circular moment of sqrt(K) + CN(0, 1) and its log-K derivative."""
    bessel_0 = i0e(k_factor / 2)
    bessel_1 = i1e(k_factor / 2)
    scale = 0.5 * np.sqrt(np.pi * k_factor)
    return scale * (bessel_0 + bessel_1), 0.5 * scale * (bessel_0 - bessel_1)


@dataclass(frozen=True)
class QuantumProbe:
    """Three sensing qubits per beacon, prepared individually or with an RF–Larmor Bell pair."""

    mode: str = "bell"
    carrier_hz: float = 2.402e9
    tone_spacing_hz: float = 76e6
    larmor_hz_per_ut: float = 28_024.95
    interrogation_s: float = 30e-6
    magnetic_noise_ut: float = 0.07
    bell_contrast: float = 0.96

    def __post_init__(self) -> None:
        if self.mode not in ("bell", "product"):
            raise ValueError("Probe mode must be 'bell' or 'product'.")
        if min(self.carrier_hz, self.tone_spacing_hz, self.interrogation_s) <= 0:
            raise ValueError("Probe frequencies and interrogation time must be positive.")
        if self.magnetic_noise_ut < 0 or not 0 < self.bell_contrast <= 1:
            raise ValueError("Invalid magnetic noise or Bell contrast.")

    @property
    def block_qubits(self) -> tuple[int, ...]:
        return (2, 1) if self.mode == "bell" else (1, 1, 1)

    def response(self, floor: Floorplan, points: np.ndarray, links: LinkState) -> ProbeResponse:
        """Return phase, contrast and spatial derivatives for each link and probe block."""
        carrier_scale = -2 * np.pi * self.carrier_hz / C_M_S
        beat_scale = -2 * np.pi * self.tone_spacing_hz / C_M_S
        magnetic_scale = 2 * np.pi * self.larmor_hz_per_ut * self.interrogation_s
        field_ut, field_gradient = floor.magnetic_field(points)
        magnetic = np.broadcast_to(
            magnetic_scale * (field_ut - floor.background_ut)[..., None], links.distance_m.shape
        )
        magnetic_gradient = np.broadcast_to(
            magnetic_scale * field_gradient[..., None, :], links.range_gradient.shape
        )

        rf, rf_slope = rician_visibility(links.phase_k)
        rf_gradient = rf_slope[..., None] * links.phase_log_k_gradient
        magnetic_visibility = np.exp(-0.5 * (magnetic_scale * self.magnetic_noise_ut) ** 2)
        carrier, beat = carrier_scale * links.distance_m, beat_scale * links.distance_m
        carrier_gradient = carrier_scale * links.range_gradient
        beat_gradient = beat_scale * links.range_gradient
        beat_visibility_gradient = 2 * rf[..., None] * rf_gradient

        if self.mode == "bell":
            contrast = self.bell_contrast * magnetic_visibility
            phases = (carrier + magnetic, beat)
            visibilities = (contrast * rf, rf**2)
            phase_gradients = (carrier_gradient + magnetic_gradient, beat_gradient)
            visibility_gradients = (contrast * rf_gradient, beat_visibility_gradient)
        else:
            phases = (carrier, magnetic, beat)
            visibilities = (rf, np.full_like(rf, magnetic_visibility), rf**2)
            phase_gradients = (carrier_gradient, magnetic_gradient, beat_gradient)
            visibility_gradients = (rf_gradient, np.zeros_like(rf_gradient), beat_visibility_gradient)

        return ProbeResponse(
            np.stack(phases, axis=-1), np.stack(visibilities, axis=-1),
            np.stack(phase_gradients, axis=-2), np.stack(visibility_gradients, axis=-2),
        )


def probe_density(
    phase: float,
    visibility: float,
    phase_gradient: np.ndarray,
    visibility_gradient: np.ndarray,
    qubits: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a qubit or GHZ block and its derivatives in the computational basis."""
    if qubits < 1 or not 0 <= visibility <= 1:
        raise ValueError("A block needs qubits and a visibility in [0, 1].")
    phase_gradient = np.asarray(phase_gradient, dtype=float)
    visibility_gradient = np.asarray(visibility_gradient, dtype=float)
    if phase_gradient.ndim != 1 or phase_gradient.shape != visibility_gradient.shape:
        raise ValueError("Gradients must be vectors of the same length.")

    dimension = 2**qubits
    density = np.zeros((dimension, dimension), dtype=complex)
    derivative = np.zeros((phase_gradient.size, dimension, dimension), dtype=complex)
    phasor = 0.5 * np.exp(-1j * phase)
    density[0, 0] = density[-1, -1] = 0.5
    density[0, -1] = visibility * phasor
    density[-1, 0] = density[0, -1].conj()
    derivative[:, 0, -1] = phasor * (visibility_gradient - 1j * visibility * phase_gradient)
    derivative[:, -1, 0] = derivative[:, 0, -1].conj()
    return density, derivative


@dataclass(frozen=True)
class EquatorialReadout:
    """Independent plus-outcome counts at fixed logical equatorial axes."""

    shots_per_axis: int = 24
    axes_rad: tuple[float, ...] = (0.0, np.pi / 2)

    def __post_init__(self) -> None:
        if self.shots_per_axis < 1 or not self.axes_rad:
            raise ValueError("Readout needs at least one preparation and one axis.")

    @property
    def preparations(self) -> int:
        return self.shots_per_axis * len(self.axes_rad)

    def probability(self, response: ProbeResponse) -> np.ndarray:
        phase = response.phase[..., None] - self.axes_rad
        return (1 + response.visibility[..., None] * np.cos(phase)) / 2

    def sample(self, response: ProbeResponse, rng: np.random.Generator) -> np.ndarray:
        return rng.binomial(self.shots_per_axis, self.probability(response))

    def log_likelihood(self, response: ProbeResponse, plus_counts: np.ndarray) -> np.ndarray:
        probability = self.probability(response)
        terms = xlogy(plus_counts, probability) + xlog1py(
            self.shots_per_axis - plus_counts, -probability
        )
        return np.sum(terms, axis=(-1, -2, -3))
