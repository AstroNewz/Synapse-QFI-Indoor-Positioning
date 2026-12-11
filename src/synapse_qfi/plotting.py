from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon
from matplotlib.ticker import (
    FuncFormatter,
    MaxNLocator,
    MultipleLocator,
    PercentFormatter,
)

from .benchmark import ESTIMATOR_NAMES, LAYOUT_NAMES

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": "#243141",
    "axes.labelcolor": "#243141",
    "axes.edgecolor": "#7b8795",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "grid.color": "#e0e6ed",
    "grid.linewidth": 0.55,
    "figure.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
}
ESTIMATOR_STYLE = {
    "trilateration": ("#315f9e", "--"),
    "ekf": ("#ab481c", "-."),
    "phase_bayes": ("#007b65", "-"),
}


def _floorplan(ax, floorplan: dict, beacons: list) -> None:
    width, height = floorplan["size_m"]
    for wall in floorplan["walls"]:
        start, end = np.array([wall["start"], wall["end"]], dtype=float)
        along = end - start
        offset = 0.5 * wall["thickness_m"] * np.array([-along[1], along[0]]) / np.linalg.norm(along)
        ax.add_patch(
            Polygon(
                [start + offset, end + offset, end - offset, start - offset],
                facecolor="#273341", edgecolor="#eef1f5", linewidth=0.45, zorder=4,
            ),
        )
    x, y = np.asarray(beacons).T
    ax.scatter(x, y, marker="^", s=29, color="white", edgecolor="#273341", linewidth=0.95, zorder=6)
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.spines[["top", "right"]].set_visible(True)


def _bounds_image(values: np.ndarray, coordinates: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    indices = [
        np.searchsorted(axis, coordinate, side="right") - 1
        for axis, coordinate in zip(edges, coordinates.T)
    ]
    image = np.full((len(edges[1]) - 1, len(edges[0]) - 1), np.nan)
    image[indices[1], indices[0]] = values
    return np.ma.masked_invalid(image)


def plot_bounds(summary: dict, bounds: np.ndarray, destination: Path) -> None:
    fields = {"qcrb_rms_m": "QCRB", "readout_crb_rms_m": "Readout CRB"}
    size = np.asarray(summary["floorplan"]["size_m"])
    divisions = np.ceil(size / summary["config"]["grid_spacing_m"]).astype(int)
    edges = [np.linspace(0, side, count + 1) for side, count in zip(size, divisions)]
    millimetres = 1_000 * np.column_stack([bounds[field] for field in fields])
    finite = millimetres[np.isfinite(millimetres) & (millimetres > 0)]
    if not finite.size:
        raise ValueError("No identifiable position bounds to plot.")
    low, high = finite.min(), finite.max()
    norm = Normalize(low, max(high, low * 1.01))
    palette = mpl.colormaps["viridis"].with_extremes(bad="#eef1f5")

    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.9, 5.65), layout="constrained", sharex=True, sharey=True)
        for row, (field, label) in enumerate(fields.items()):
            for column, (name, layout_label) in enumerate(LAYOUT_NAMES.items()):
                ax = axes[row, column]
                samples = bounds[bounds["layout"] == name]
                points = np.column_stack((samples["x_m"], samples["y_m"]))
                image = _bounds_image(1_000 * samples[field], points, edges)
                mappable = ax.pcolormesh(*edges, image, cmap=palette, norm=norm, shading="flat")
                _floorplan(ax, summary["floorplan"], summary["layouts"][name]["beacons_m"])
                ax.set_title(f"{layout_label} · {label}", loc="left")
        fig.supxlabel("x (m)", fontsize=9)
        fig.supylabel("y (m)", fontsize=9)
        colorbar = fig.colorbar(mappable, ax=axes, pad=0.025, shrink=0.84, aspect=30, ticks=MaxNLocator(5))
        colorbar.set_label("Local RMS bound (mm)")
        fig.savefig(destination)
        plt.close(fig)


def plot_trajectories(summary: dict, tracking: np.ndarray, destination: Path) -> None:
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.07, right=0.985, bottom=0.19, top=0.91, wspace=0.11)
        for ax, (name, label) in zip(axes, LAYOUT_NAMES.items()):
            layout = tracking[tracking["layout"] == name]
            truth = layout[layout["estimator"] == "phase_bayes"]
            ax.set_axisbelow(True)
            ax.grid(visible=True)
            ax.plot(truth["x_m"], truth["y_m"], color="#435164", lw=2.65, zorder=3, label="Reference")
            for estimator, (color, linestyle) in ESTIMATOR_STYLE.items():
                path = layout[layout["estimator"] == estimator]
                phase = estimator == "phase_bayes"
                ax.plot(
                    path["estimate_x_m"], path["estimate_y_m"], color=color, ls=linestyle,
                    lw=1.3 if phase else 0.95, alpha=1 if phase else 0.78,
                    zorder=5 if phase else 2, label=ESTIMATOR_NAMES[estimator],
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
    error_mm = 1_000 * tracking["error_m"]
    positive = error_mm[error_mm > 0]
    display_floor = 0.8 * positive.min() if positive.size else 1e-3
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained", sharex=True, sharey=True)
        for ax, (name, label) in zip(axes, LAYOUT_NAMES.items()):
            for estimator, (color, linestyle) in ESTIMATOR_STYLE.items():
                match = (tracking["layout"] == name) & (tracking["estimator"] == estimator)
                ax.ecdf(
                    np.maximum(error_mm[match], display_floor), compress=True,
                    color=color, ls=linestyle, lw=1.45, label=ESTIMATOR_NAMES[estimator],
                )
            ax.set_title(label, loc="left")
            ax.set(xlabel="Position error (mm)", xscale="log", ylim=(0, 1.02))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.4g}"))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_yticks(np.linspace(0, 1, 5))
            ax.tick_params(axis="x", which="minor", length=2)
            ax.set_axisbelow(True)
            ax.grid(visible=True, which="major")
        axes[0].set_ylabel("Frames at or below threshold")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
        fig.savefig(destination)
        plt.close(fig)
