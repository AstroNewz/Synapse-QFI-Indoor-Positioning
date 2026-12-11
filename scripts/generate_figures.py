"""Regenerate the PNG diagnostics and optionally sync the README tables."""

import argparse
import json
from math import comb
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from synapse_qfi.benchmark import ESTIMATOR_NAMES, LAYOUT_NAMES
from synapse_qfi.plotting import plot_bounds, plot_error_cdf, plot_trajectories


START = "<!-- benchmark:start -->"
END = "<!-- benchmark:end -->"


def _number(value: float | None, scale: float = 1, digits: int = 3) -> str:
    return f"{scale * value:.{digits}f}" if value is not None else "∞"


def benchmark_markdown(summary: dict) -> str:
    config = summary["config"]
    candidates = len(summary["candidate_positions_m"])
    search = summary["placement_search"]["method"]
    if search == "exhaustive":
        search_description = f"exhaustive search over {comb(candidates, config['beacon_count']):,} layouts"
    else:
        search_description = "greedy placement followed by one-beacon exchange"
    lines = [
        "## Reference benchmark",
        "",
        f"The reference run used seed `{config['seed']}` and {config['steps']} steps sampled at "
        f"{config['dt_s']:.2f} s intervals. The `{config['probe_mode']}` probe used {config['shots_per_axis']} preparations "
        f"per readout axis and beacon. The `{config['criterion']}` criterion used {search_description}. "
        f"Each layout used {config['beacon_count']} of {candidates} candidates and was scored over "
        f"{summary['grid_points']} free cells at a target spacing of {config['grid_spacing_m']:g} m.",
        "",
        "| Layout | Candidate indices | Mean log det QFIM | Mean QCRB trace (cm²) | "
        "Median QCRB RMS (cm) | Median readout CRB RMS (cm) | Median RSSI CRB RMS (m) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    tracks = []
    for name, label in LAYOUT_NAMES.items():
        layout = summary["layouts"][name]
        design = layout["design"]
        indices = ", ".join(map(str, layout["candidate_indices"]))
        row = [
            label, indices, _number(design["mean_logdet_qfim"]),
            _number(design["mean_qcrb_trace_m2"], 10_000),
            _number(design["median_qcrb_rms_m"], 100),
            _number(design["median_readout_crb_rms_m"], 100),
            _number(design["median_rssi_crb_rms_m"]),
        ]
        lines.append("| " + " | ".join(row) + " |")
        for key, estimator in ESTIMATOR_NAMES.items():
            metrics = layout["tracking"][key]
            errors = [_number(metrics[field], digits=4) for field in ("rmse_m", "median_m", "p95_m")]
            row = [label, estimator, *errors]
            tracks.append("| " + " | ".join(row) + " |")
    lines.extend([
        "",
        "| Layout | Estimator | Position RMSE (m) | Median error (m) | 95th percentile error (m) |",
        "| --- | --- | ---: | ---: | ---: |",
        *tracks,
        "",
    ])
    return "\n".join(lines)


def sync_readme(path: Path, summary: dict, *, check: bool) -> None:
    original = path.read_text(encoding="utf-8")
    before, start, tail = original.partition(START)
    _, end, after = tail.partition(END)
    if not start or not end:
        raise ValueError("README is missing benchmark markers.")
    updated = before + start + "\n\n" + benchmark_markdown(summary).rstrip() + "\n\n" + end + after
    if check and original != updated:
        raise SystemExit("README benchmark tables differ from the saved results.")
    if not check:
        path.write_text(updated, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update-readme", action="store_true")
    mode.add_argument("--check-readme", action="store_true")
    args = parser.parse_args()
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    bounds, tracking = (
        np.genfromtxt(args.results / filename, delimiter=",", names=True, dtype=None, encoding="utf-8")
        for filename in ("bounds.csv", "tracking.csv")
    )
    args.assets.mkdir(parents=True, exist_ok=True)
    plot_bounds(summary, bounds, args.assets / "qcrb_heatmaps.png")
    plot_trajectories(summary, tracking, args.assets / "trajectory.png")
    plot_error_cdf(tracking, args.assets / "error_cdf.png")
    if args.update_readme or args.check_readme:
        sync_readme(Path("README.md"), summary, check=args.check_readme)
    print(f"Saved three figures in {args.assets.resolve()}")


if __name__ == "__main__":
    main()
