"""Local information matrices and Cramér–Rao bounds in position coordinates."""

from dataclasses import dataclass

import numpy as np

from .quantum_sensor import EquatorialReadout, ProbeResponse


def density_qfim(density: np.ndarray, derivative: np.ndarray) -> np.ndarray:
    """Exact SLD quantum information from a density matrix and its first derivatives."""
    density = np.asarray(density, dtype=complex)
    derivative = np.asarray(derivative, dtype=complex)
    if density.ndim != 2 or density.shape[0] != density.shape[1]:
        raise ValueError("Density must be a square matrix.")
    if derivative.ndim != 3 or derivative.shape[1:] != density.shape:
        raise ValueError("Derivatives must have shape (parameters, *density.shape).")

    eigenvalues, basis = np.linalg.eigh(density)
    if eigenvalues[0] < -1e-12:
        raise ValueError("Density must be positive semidefinite.")
    transformed = basis.conj().T @ derivative @ basis
    weights = eigenvalues[:, None] + eigenvalues
    inverse = np.divide(2.0, weights, out=np.zeros_like(weights), where=weights > 1e-14)
    return np.einsum("iab,jab,ab->ij", transformed, transformed.conj(), inverse).real


def quantum_fim(
    response: ProbeResponse, preparations: int = 1, *, per_link: bool = False
) -> np.ndarray:
    """Exact QFIM for independent logical equatorial blocks."""
    phase_term = response.visibility[..., None] * response.phase_gradient
    complement = 1 - response.visibility**2
    contrast_term = np.divide(
        response.visibility_gradient, np.sqrt(np.maximum(complement, 0))[..., None],
        out=np.zeros_like(response.visibility_gradient), where=complement[..., None] > 0,
    )
    matrix = preparations * (
        np.einsum("...lbi,...lbj->...lij", phase_term, phase_term)
        + np.einsum("...lbi,...lbj->...lij", contrast_term, contrast_term)
    )
    return matrix if per_link else np.sum(matrix, axis=-3)


def classical_fim(
    response: ProbeResponse, readout: EquatorialReadout, *, per_link: bool = False
) -> np.ndarray:
    """Exact binomial FIM of the same preparations measured along fixed axes."""
    angle = response.phase[..., None] - readout.axes_rad
    cosine, sine = np.cos(angle), np.sin(angle)
    mean = response.visibility[..., None] * cosine
    gradient = (
        cosine[..., None] * response.visibility_gradient[..., None, :]
        - (response.visibility[..., None] * sine)[..., None] * response.phase_gradient[..., None, :]
    )
    complement = 1 - mean**2
    score = np.divide(
        gradient, np.sqrt(np.maximum(complement, 0))[..., None],
        out=np.zeros_like(gradient), where=complement[..., None] > 0,
    )
    matrix = readout.shots_per_axis * np.einsum("...lbai,...lbaj->...lij", score, score)
    return matrix if per_link else np.sum(matrix, axis=-3)


def gaussian_mean_fim(mean_gradient: np.ndarray, deviation: np.ndarray) -> np.ndarray:
    """Classical FIM for independent Gaussian readings with locally fixed variance."""
    score = mean_gradient / deviation[..., None]
    return np.einsum("...li,...lj->...ij", score, score)


@dataclass(frozen=True)
class CramerRaoBound:
    covariance: np.ndarray
    trace: np.ndarray
    rank: np.ndarray


def cramer_rao(information: np.ndarray, rtol: float = 1e-12) -> CramerRaoBound:
    """Invert identifiable matrices and report infinite total variance for singular ones."""
    information = np.asarray(information, dtype=float)
    eigenvalues, vectors = np.linalg.eigh(information)
    cutoff = rtol * np.max(np.abs(eigenvalues), axis=-1, keepdims=True)
    if np.any(eigenvalues < -cutoff):
        raise ValueError("Information must be positive semidefinite.")
    identifiable = eigenvalues > cutoff
    rank = np.count_nonzero(identifiable, axis=-1)
    full_rank = rank == information.shape[-1]
    inverse = np.divide(1, eigenvalues, out=np.zeros_like(eigenvalues), where=identifiable)
    covariance = (vectors * inverse[..., None, :]) @ np.swapaxes(vectors, -1, -2)
    covariance = np.where(full_rank[..., None, None], covariance, np.nan)
    trace = np.where(full_rank, np.sum(inverse, axis=-1), np.inf)
    return CramerRaoBound(covariance, trace, rank)
