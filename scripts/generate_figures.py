import argparse
import json
from math import comb
from pathlib import Path

import matplotlib
import numpy as np

from synapse_qfi.benchmark import ESTIMATOR_NAMES, LAYOUT_NAMES
from synapse_qfi.plotting import plot_bounds, plot_error_cdf, plot_trajectories


def _number(value: float | None, scale: float = 1_000, digits: int = 2) -> str:
    return f"{scale * value:,.{digits}f}" if value is not None else "n/a"


def abstract_markdown(summary: dict) -> str:
    config = summary["config"]
    mode = "Bell" if config["probe_mode"] == "bell" else "product"
    uniform, optimized = (
        _number(summary["layouts"][name]["tracking"]["phase_bayes"]["rmse_m"])
        for name in LAYOUT_NAMES
    )
    return (
        "Synapse uses quantum Fisher information to place indoor beacons and track positions with "
        "Bell or product probes under concrete-wall loss, Rician fading, and mapped geomagnetic anomalies. "
        f"In the {config['steps']}-frame {mode} probe simulation, phase-tracking RMSE was "
        f"**{uniform} mm** with uniform placement and **{optimized} mm** with QFI-optimized placement."
    )


def benchmark_markdown(summary: dict) -> str:
    config = summary["config"]
    candidates = len(summary["candidate_positions_m"])
    beacon_count = config["beacon_count"]
    criterion = {"logdet": "D-optimal", "trace": "A-optimal"}[config["criterion"]]
    search = summary["placement_search"]["method"]
    if search == "exhaustive":
        search_description = f"scored all {comb(candidates, beacon_count):,} layouts"
    else:
        search_description = "used greedy placement and one-beacon exchanges"
    layouts = [summary["layouts"][name] for name in LAYOUT_NAMES]
    sites = [", ".join(map(str, layout["candidate_indices"])) for layout in layouts]
    lines = [
        f"The run used seed `{config['seed']}`, a {config['dt_s']:.2f} s sample interval, "
        f"and {config['shots_per_axis']} preparations per readout axis and beacon. "
        f"Each layout uses {beacon_count} of {candidates} perimeter sites. "
        f"The {criterion} search {search_description} on {summary['grid_points']} free cells "
        f"with a target spacing of {config['grid_spacing_m']:g} m.",
        "",
        "| Placement metric | Uniform | QFI-optimized |",
        "| --- | ---: | ---: |",
        f"| Candidate indices | `{sites[0]}` | `{sites[1]}` |",
    ]
    for label, field, scale, digits in (
        ("Mean log det QFIM", "mean_logdet_qfim", 1, 3),
        ("Mean QCRB trace (mm²)", "mean_qcrb_trace_m2", 1_000_000, 2),
        ("Median QCRB RMS (mm)", "median_qcrb_rms_m", 1_000, 2),
        ("Median equatorial CRB RMS (mm)", "median_readout_crb_rms_m", 1_000, 2),
        ("Median RSSI CRB RMS (mm)", "median_rssi_crb_rms_m", 1_000, 2),
    ):
        values = [_number(layout["design"][field], scale, digits) for layout in layouts]
        lines.append(f"| {label} | {values[0]} | {values[1]} |")

    lines.extend([
        "",
        "| Tracker | Uniform RMSE (mm) | QFI RMSE (mm) | Uniform p95 (mm) | QFI p95 (mm) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for estimator, label in ESTIMATOR_NAMES.items():
        cells = [label]
        for metric in ("rmse_m", "p95_m"):
            for layout in layouts:
                tracking = layout["tracking"]
                value = tracking[estimator][metric]
                text = _number(value)
                best = min(result[metric] for result in tracking.values())
                cells.append(f"**{text}**" if value == best else text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cdf_caption(summary: dict) -> str:
    uniform, optimized = (
        _number(summary["layouts"][name]["tracking"]["phase_bayes"]["median_m"])
        for name in LAYOUT_NAMES
    )
    return (
        f"*Median phase error is {uniform} mm with uniform placement "
        f"and {optimized} mm with QFI-optimized placement.*"
    )


def sync_readme(path: Path, summary: dict, *, check: bool) -> None:
    original = path.read_text(encoding="utf-8")
    updated = original
    for name, content in (
        ("abstract", abstract_markdown(summary)),
        ("benchmark", benchmark_markdown(summary)),
        ("cdf", cdf_caption(summary)),
    ):
        before, start, tail = updated.partition(f"<!-- {name}:start -->")
        _, end, after = tail.partition(f"<!-- {name}:end -->")
        if not start or not end:
            raise ValueError(f"README is missing {name} markers.")
        updated = before + start + "\n\n" + content + "\n\n" + end + after
    if check and original != updated:
        raise SystemExit("README metrics differ from the saved summary.")
    if not check:
        path.write_text(updated, encoding="utf-8", newline="\n")


def main() -> None:
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Render benchmark figures and sync the README.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update-readme", action="store_true")
    mode.add_argument("--check-readme", action="store_true")
    args = parser.parse_args()
    summary_path = args.results / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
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
    print(f"Wrote 3 PNGs to {args.assets.as_posix()}")
    if args.check_readme:
        print(f"README metrics match {summary_path.as_posix()}")


if __name__ == "__main__":
    main()
