"""Publication figures from the exported floorplan and benchmark tables."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Polygon

from .benchmark import ESTIMATOR_NAMES, LAYOUT_NAMES


STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "semibold",
    "figure.facecolor": "white",
    "savefig.dpi": 300,
}
ESTIMATOR_STYLE = {
    "trilateration": ("#5665a4", "--"),
    "ekf": ("#bd522d", "-."),
    "phase_bayes": ("#007c68", "-"),
}


def _floorplan(ax, floorplan: dict, beacons: list) -> None:
    width, height = floorplan["size_m"]
    for wall in floorplan["walls"]:
        start, end = np.array([wall["start"], wall["end"]], dtype=float)
        along = end - start
        offset = 0.5 * wall["thickness_m"] * np.array([-along[1], along[0]]) / np.linalg.norm(along)
        ax.add_patch(
            Polygon([start + offset, end + offset, end - offset, start - offset],
                    facecolor="#33383f", edgecolor="none", zorder=4),
        )
    x, y = np.asarray(beacons).T
    ax.scatter(x, y, marker="^", s=29, color="#ffffff", edgecolor="#171e29", linewidth=0.85, zorder=6)
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal")
    ax.spines[["top", "right"]].set_visible(True)


def _bounds_image(values: np.ndarray, coordinates: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    indices = [np.searchsorted(axis, coordinate, side="right") - 1 for axis, coordinate in zip(edges, coordinates.T)]
    image = np.full((len(edges[1]) - 1, len(edges[0]) - 1), np.nan)
    image[indices[1], indices[0]] = values
    return np.ma.masked_invalid(image)


def plot_bounds(summary: dict, bounds: np.ndarray, destination: Path) -> None:
    fields = {"qcrb_rms_m": "QCRB", "readout_crb_rms_m": "Readout CRB"}
    size = np.asarray(summary["floorplan"]["size_m"])
    divisions = np.ceil(size / summary["config"]["grid_spacing_m"]).astype(int)
    edges = [np.linspace(0, side, count + 1) for side, count in zip(size, divisions)]
    centimetres = 100 * np.column_stack([bounds[field] for field in fields])
    finite = centimetres[np.isfinite(centimetres) & (centimetres > 0)]
    if not finite.size:
        raise ValueError("No identifiable position bounds to plot.")
    low, high = finite.min(), finite.max()
    norm = LogNorm(low, max(high, low * 1.01))

    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.1), layout="constrained", sharex=True, sharey=True)
        for row, (field, label) in enumerate(fields.items()):
            for column, (name, layout_label) in enumerate(LAYOUT_NAMES.items()):
                ax = axes[row, column]
                samples = bounds[bounds["layout"] == name]
                points = np.column_stack((samples["x_m"], samples["y_m"]))
                image = _bounds_image(100 * samples[field], points, edges)
                mappable = ax.pcolormesh(*edges, image, cmap="cividis_r", norm=norm, shading="flat")
                _floorplan(ax, summary["floorplan"], summary["layouts"][name]["beacons_m"])
                ax.set_title(f"{layout_label} · {label}", loc="left")
        fig.supxlabel("x (m)")
        fig.supylabel("y (m)")
        colorbar = fig.colorbar(mappable, ax=axes, pad=0.02, shrink=0.81, aspect=30)
        ticks = np.geomspace(low, norm.vmax, num=5)
        colorbar.set_ticks(ticks, labels=[f"{tick:.2f}" for tick in ticks])
        colorbar.minorticks_off()
        colorbar.set_label(r"$\sqrt{\mathrm{tr}(\mathrm{CRB})}$ (cm)")
        fig.savefig(destination)
        plt.close(fig)


def plot_trajectories(summary: dict, tracking: np.ndarray, destination: Path) -> None:
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.3), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.07, right=0.985, bottom=0.17, top=0.90, wspace=0.10)
        for ax, (name, label) in zip(axes, LAYOUT_NAMES.items()):
            layout = tracking[tracking["layout"] == name]
            truth = layout[layout["estimator"] == "phase_bayes"]
            ax.plot(truth["x_m"], truth["y_m"], color="#242832", lw=3.0, label="Reference")
            for estimator, (color, linestyle) in ESTIMATOR_STYLE.items():
                path = layout[layout["estimator"] == estimator]
                ax.plot(
                    path["estimate_x_m"], path["estimate_y_m"], color=color, ls=linestyle,
                    lw=1.15, alpha=0.94, label=ESTIMATOR_NAMES[estimator],
                )
            _floorplan(ax, summary["floorplan"], summary["layouts"][name]["beacons_m"])
            ax.set_title(label, loc="left")
            ax.set_xlabel("x (m)")
        axes[0].set_ylabel("y (m)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncols=4, frameon=False)
        fig.savefig(destination)
        plt.close(fig)


def plot_error_cdf(tracking: np.ndarray, destination: Path) -> None:
    error = tracking["error_m"]
    minimum = error[error > 0].min() if np.any(error > 0) else 1e-6
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.45), layout="constrained", sharex=True, sharey=True)
        for ax, (name, label) in zip(axes, LAYOUT_NAMES.items()):
            for estimator, (color, linestyle) in ESTIMATOR_STYLE.items():
                match = (tracking["layout"] == name) & (tracking["estimator"] == estimator)
                ordered = np.sort(np.maximum(error[match], 0.8 * minimum))
                probability = np.arange(1, len(ordered) + 1) / len(ordered)
                ax.step(ordered, probability, where="post", color=color, ls=linestyle,
                        lw=1.5, label=ESTIMATOR_NAMES[estimator])
            ax.set(title=label, xlabel="Position error (m)", xscale="log", ylim=(0, 1.02))
            ax.grid(visible=True, which="major", color="#d8dde3", linewidth=0.6)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Empirical cumulative probability")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
        fig.savefig(destination)
        plt.close(fig)
