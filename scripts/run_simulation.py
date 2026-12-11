"""Run the paired beacon-placement and trajectory benchmark."""

import argparse
from pathlib import Path

from synapse_qfi.benchmark import BenchmarkConfig, ESTIMATOR_NAMES, LAYOUT_NAMES, run_benchmark, write_results


def main() -> None:
    defaults = BenchmarkConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--beacons", type=int, default=defaults.beacon_count)
    parser.add_argument("--grid-spacing", type=float, default=defaults.grid_spacing_m, metavar="METRES")
    parser.add_argument("--criterion", choices=("logdet", "trace"), default=defaults.criterion)
    parser.add_argument("--probe", choices=("bell", "product"), default=defaults.probe_mode)
    parser.add_argument("--shots", type=int, default=defaults.shots_per_axis, help="preparations per axis")
    parser.add_argument("--particles", type=int, default=defaults.particles)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    config = BenchmarkConfig(
        seed=args.seed, steps=args.steps, beacon_count=args.beacons, grid_spacing_m=args.grid_spacing,
        criterion=args.criterion, probe_mode=args.probe, shots_per_axis=args.shots, particles=args.particles,
    )
    print(f"Running {config.steps} steps with seed {config.seed}", flush=True)
    summary = write_results(run_benchmark(config), args.output)
    for layout, result in summary["layouts"].items():
        print(LAYOUT_NAMES[layout])
        for estimator, metrics in result["tracking"].items():
            print(f"  {ESTIMATOR_NAMES[estimator]:20s} RMSE {metrics['rmse_m']:.4f} m")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
