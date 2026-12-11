"""Discrete D- and A-optimal placement using additive beacon information."""

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np


def perimeter_candidates(size_m: tuple[float, float], count: int, inset_m: float) -> np.ndarray:
    """Space candidates uniformly in arc length on an inset rectangular perimeter."""
    width, height = np.asarray(size_m) - 2 * inset_m
    if count < 1 or inset_m < 0 or min(width, height) <= 0:
        raise ValueError("Invalid perimeter count or inset.")
    distance = np.arange(count) * (2 * (width + height) / count)
    x = np.interp(distance, [0, width, width + height, 2 * width + height], [0, width, width, 0])
    y = np.interp(
        distance, [0, width, width + height, 2 * width + height, 2 * (width + height)],
        [0, 0, height, height, 0],
    )
    return np.column_stack((x, y)) + inset_m


def uniform_indices(candidate_count: int, beacon_count: int) -> tuple[int, ...]:
    if not 1 <= beacon_count <= candidate_count:
        raise ValueError("Beacon count must fit the candidate set.")
    return tuple(index * candidate_count // beacon_count for index in range(beacon_count))


def design_score(information: np.ndarray, criterion: str, ridge: float = 1e-6) -> float:
    """Score a grid of information matrices. Larger is better for either criterion."""
    if ridge <= 0:
        raise ValueError("The design ridge must be positive.")
    regularized = information + ridge * np.eye(information.shape[-1])
    if criterion == "logdet":
        sign, logdet = np.linalg.slogdet(regularized)
        if np.any(sign <= 0):
            raise ValueError("Design information must be positive semidefinite.")
        return float(np.mean(logdet))
    if criterion == "trace":
        return float(-np.mean(np.sum(1 / np.linalg.eigvalsh(regularized), axis=-1)))
    raise ValueError("Criterion must be 'logdet' or 'trace'.")


@dataclass(frozen=True)
class Placement:
    indices: tuple[int, ...]
    score: float
    baseline_score: float
    method: str


def optimize_beacons(
    link_qfim: np.ndarray,
    beacon_count: int,
    criterion: str = "logdet",
    ridge: float = 1e-6,
    *,
    exhaustive_limit: int = 20_000,
) -> Placement:
    """Enumerate small candidate sets and use deterministic exchange for larger ones."""
    link_qfim = np.asarray(link_qfim, dtype=float)
    if link_qfim.ndim != 4 or len(link_qfim) == 0 or link_qfim.shape[-1] != link_qfim.shape[-2]:
        raise ValueError("Expected (grid points, candidates, dimension, dimension) QFIMs.")
    if exhaustive_limit < 0:
        raise ValueError("The exhaustive search limit must be nonnegative.")
    candidates = range(link_qfim.shape[1])
    uniform = uniform_indices(len(candidates), beacon_count)

    def information(indices: tuple[int, ...]) -> np.ndarray:
        return link_qfim[:, indices].sum(axis=1)

    def score(total: np.ndarray) -> float:
        return design_score(total, criterion, ridge)

    baseline_score = score(information(uniform))
    if comb(len(candidates), beacon_count) <= exhaustive_limit:
        indices = max(combinations(candidates, beacon_count), key=lambda subset: score(information(subset)))
        return Placement(indices, score(information(indices)), baseline_score, "exhaustive")

    total = information(())
    greedy: tuple[int, ...] = ()
    for _ in range(beacon_count):
        remaining = (index for index in candidates if index not in greedy)
        selected = max(remaining, key=lambda index: score(total + link_qfim[:, index]))
        greedy = tuple(sorted((*greedy, selected)))
        total += link_qfim[:, selected]

    def exchange(indices: tuple[int, ...]) -> tuple[tuple[int, ...], float]:
        current = score(information(indices))
        while True:
            best, best_score = indices, current
            for removed in indices:
                retained = tuple(index for index in indices if index != removed)
                partial = information(retained)
                for added in candidates:
                    if added not in indices:
                        candidate_score = score(partial + link_qfim[:, added])
                        if candidate_score > best_score + 1e-12:
                            best = tuple(sorted((*retained, added)))
                            best_score = candidate_score
            if best == indices:
                return best, best_score
            indices, current = best, score(information(best))

    indices, value = max((exchange(uniform), exchange(greedy)), key=lambda pair: pair[1])
    return Placement(indices, value, baseline_score, "exchange")
