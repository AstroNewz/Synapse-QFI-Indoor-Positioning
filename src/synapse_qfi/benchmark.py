"""Reference floorplan, paired layout benchmark, and result export."""

import csv
import json
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from .beacon_optimizer import optimize_beacons, perimeter_candidates, uniform_indices
from .environment import Floorplan, MagneticAnomaly, RicianChannel, Wall, cell_grid
from .estimators import PhaseBayesTracker, RadioMap, rssi_ekf, rssi_trilateration
from .fisher_bounds import classical_fim, cramer_rao, gaussian_mean_fim, quantum_fim
from .quantum_sensor import EquatorialReadout, QuantumProbe


LAYOUT_NAMES = {"uniform": "Uniform", "qfi_optimal": "QFI-optimized"}
ESTIMATOR_NAMES = {
    "trilateration": "RSSI trilateration",
    "ekf": "RSSI EKF",
    "phase_bayes": "Phase Bayes",
}
BOUND_COLUMNS = ("qcrb_rms_m", "readout_crb_rms_m", "rssi_crb_rms_m")
CANDIDATE_COUNT = 24
DESIGN_RIDGE_M_INV2 = 1e-6


@dataclass(frozen=True)
class BenchmarkConfig:
    seed: int = 1729
    steps: int = 200
    dt_s: float = 0.1
    beacon_count: int = 4
    grid_spacing_m: float = 0.5
    criterion: str = "logdet"
    probe_mode: str = "bell"
    shots_per_axis: int = 24
    particles: int = 768

    def __post_init__(self) -> None:
        if self.seed < 0 or self.steps < 2 or min(self.dt_s, self.grid_spacing_m) <= 0:
            raise ValueError("Invalid seed, step count, time step or grid spacing.")
        if not 3 <= self.beacon_count <= CANDIDATE_COUNT:
            raise ValueError(f"Beacon count must be in [3, {CANDIDATE_COUNT}].")


@dataclass(frozen=True)
class LayoutRun:
    indices: tuple[int, ...]
    design: dict
    bounds_m: np.ndarray
    estimates_m: dict[str, np.ndarray]


@dataclass(frozen=True)
class BenchmarkRun:
    config: BenchmarkConfig
    floor: Floorplan
    candidate_m: np.ndarray
    grid_m: np.ndarray
    truth_m: np.ndarray
    layouts: dict[str, LayoutRun]
    placement_method: str


def reference_floorplan() -> Floorplan:
    return Floorplan(
        size_m=(12.0, 9.0),
        walls=(
            Wall((4.2, 0.0), (4.2, 2.5)),
            Wall((4.2, 3.9), (4.2, 6.5), loss_db=14.0),
            Wall((8.4, 3.0), (8.4, 6.1)),
            Wall((8.4, 7.15), (12.0, 7.15)),
            Wall((0.0, 6.5), (2.8, 6.5)),
        ),
        anomalies=(
            MagneticAnomaly((3.0, 2.6), 7.2, 1.15),
            MagneticAnomaly((7.2, 5.5), -8.8, 1.5),
            MagneticAnomaly((9.5, 3.3), 6.4, 0.9),
            MagneticAnomaly((3.6, 7.45), 5.2, 1.25),
        ),
    )


def reference_trajectory(steps: int) -> np.ndarray:
    waypoints = np.array([
        (1.15, 1.10), (2.80, 2.80), (4.20, 3.14), (6.00, 2.10), (8.40, 2.00),
        (10.40, 3.30), (10.20, 5.40), (9.60, 6.55), (7.30, 6.58),
        (6.30, 7.70), (4.20, 7.40), (2.10, 8.10),
    ])
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))]
    curve = PchipInterpolator(length, waypoints, axis=0)
    return curve(np.linspace(0.0, length[-1], steps))


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _bounds(model: RadioMap, probe: QuantumProbe, readout: EquatorialReadout, grid: np.ndarray):
    links = model.links(grid)
    response = probe.response(model.floor, grid, links)
    qfim = quantum_fim(response, readout.preparations)
    _, rssi_deviation = model.channel.rssi_moments(links)
    matrices = (qfim, classical_fim(response, readout), gaussian_mean_fim(links.power_gradient, rssi_deviation))
    quantum, readout_bound, rssi = (cramer_rao(matrix) for matrix in matrices)
    design = {
        "mean_logdet_qfim": _finite(np.mean(np.linalg.slogdet(qfim)[1])),
        "mean_qcrb_trace_m2": _finite(np.mean(quantum.trace)),
        "median_qcrb_rms_m": _finite(np.median(np.sqrt(quantum.trace))),
        "median_readout_crb_rms_m": _finite(np.median(np.sqrt(readout_bound.trace))),
        "median_rssi_crb_rms_m": _finite(np.median(np.sqrt(rssi.trace))),
        "singular_qfim_cells": int(np.count_nonzero(quantum.rank < model.floor.dimension)),
    }
    return design, np.sqrt(np.column_stack((quantum.trace, readout_bound.trace, rssi.trace)))


def tracking_metrics(truth_m: np.ndarray, estimate_m: np.ndarray) -> dict[str, float]:
    error = np.linalg.norm(estimate_m - truth_m, axis=-1)
    return {
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "median_m": float(np.median(error)),
        "p95_m": float(np.quantile(error, 0.95)),
    }


def run_benchmark(config: BenchmarkConfig) -> BenchmarkRun:
    floor = reference_floorplan()
    channel = RicianChannel()
    probe = QuantumProbe(mode=config.probe_mode)
    readout = EquatorialReadout(shots_per_axis=config.shots_per_axis)
    candidate_m = perimeter_candidates(floor.size_m, CANDIDATE_COUNT, inset_m=0.55)
    grid_m, _ = cell_grid(floor, config.grid_spacing_m)
    grid_m = grid_m[floor.contains(grid_m)]
    truth = reference_trajectory(config.steps)
    if not np.all(floor.contains(candidate_m)) or not np.all(floor.contains(truth)):
        raise RuntimeError("The reference trajectory or a beacon intersects a wall.")

    candidate_links = channel.evaluate(floor, grid_m, candidate_m)
    candidate_response = probe.response(floor, grid_m, candidate_links)
    information = quantum_fim(candidate_response, readout.preparations, per_link=True)
    placement = optimize_beacons(
        information, config.beacon_count, config.criterion, ridge=DESIGN_RIDGE_M_INV2,
    )
    selections = {
        "uniform": (uniform_indices(len(candidate_m), config.beacon_count), placement.baseline_score),
        "qfi_optimal": (placement.indices, placement.score),
    }

    def generator(stream: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([config.seed, stream]))

    layouts = {}
    for layout, (indices, score) in selections.items():
        model = RadioMap(floor, channel, candidate_m[list(indices)])
        design, bounds = _bounds(model, probe, readout, grid_m)
        design["optimizer_score"] = score
        links = model.links(truth)
        rssi = channel.sample_rssi(links, generator(0))
        counts = readout.sample(probe.response(floor, truth, links), generator(1))
        range_estimate = rssi_trilateration(model, rssi)
        estimates = {
            "trilateration": range_estimate,
            "ekf": rssi_ekf(model, rssi, config.dt_s, range_estimate[0]),
            "phase_bayes": PhaseBayesTracker(model, probe, readout, config.particles).track(
                rssi, counts, config.dt_s, generator(2),
            ),
        }
        layouts[layout] = LayoutRun(indices, design, bounds, estimates)
    return BenchmarkRun(config, floor, candidate_m, grid_m, truth, layouts, placement.method)


def _write_csv(path: Path, columns, records) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(records)


def write_results(run: BenchmarkRun, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": 1,
        "config": asdict(run.config),
        "software": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "matplotlib")},
        },
        "channel": asdict(RicianChannel()),
        "probe": asdict(QuantumProbe(mode=run.config.probe_mode)),
        "readout": asdict(EquatorialReadout(shots_per_axis=run.config.shots_per_axis)),
        "floorplan": asdict(run.floor),
        "candidate_positions_m": run.candidate_m.tolist(),
        "grid_points": len(run.grid_m),
        "placement_search": {"method": run.placement_method, "ridge_m_inv2": DESIGN_RIDGE_M_INV2},
        "layouts": {},
    }
    for layout, result in run.layouts.items():
        summary["layouts"][layout] = {
            "candidate_indices": list(result.indices),
            "beacons_m": run.candidate_m[list(result.indices)].tolist(),
            "design": result.design,
            "tracking": {
                name: tracking_metrics(run.truth_m, estimate)
                for name, estimate in result.estimates_m.items()
            },
        }
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    _write_csv(
        directory / "summary.csv", ("layout", "estimator", "rmse_m", "median_m", "p95_m"),
        (
            (layout, estimator, *metrics.values())
            for layout, result in summary["layouts"].items()
            for estimator, metrics in result["tracking"].items()
        ),
    )
    _write_csv(
        directory / "bounds.csv", ("layout", "x_m", "y_m", *BOUND_COLUMNS),
        (
            (layout, *point, *bounds)
            for layout, result in run.layouts.items()
            for point, bounds in zip(run.grid_m, result.bounds_m)
        ),
    )
    _write_csv(
        directory / "tracking.csv",
        ("layout", "estimator", "step", "time_s", "x_m", "y_m", "estimate_x_m", "estimate_y_m", "error_m"),
        (
            (layout, estimator, step, step * run.config.dt_s, *truth, *point, np.linalg.norm(point - truth))
            for layout, result in run.layouts.items()
            for estimator, estimate in result.estimates_m.items()
            for step, (truth, point) in enumerate(zip(run.truth_m, estimate))
        ),
    )
    return summary
