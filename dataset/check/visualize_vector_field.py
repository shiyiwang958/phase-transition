#!/usr/bin/env python3
"""Render a vector-field check plot over the generated training points."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import vector_field as vf  # noqa: E402


BASIN_COLORS = np.array(["#d55e00", "#0072b2", "#009e73"])
DEFAULT_DATASET = PROJECT_ROOT / "dataset" / "multi_posterior" / "data" / "posterior_000" / "train.npz"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "training_vector_field_check.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize the vector field on all training initial points.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="training .npz file")
    parser.add_argument("--radius", type=float, default=math.sqrt(vf.VARIANCE), help="disk radius in the simplex plane")
    parser.add_argument("--vector-scale", type=float, default=0.35, help="Matplotlib quiver arrow length multiplier")
    parser.add_argument("--point-size", type=float, default=8.0, help="scatter marker size for initial points")
    parser.add_argument("--dpi", type=vf.positive_int, default=220, help="output PNG resolution")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output plot path")
    return parser.parse_args()


def load_training_data(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    with np.load(path) as data:
        points = data["points"].astype(float, copy=False)
        vectors = data["vectors"].astype(float, copy=False)
        labels = data["labels"].astype(np.int64, copy=False) if "labels" in data.files else None
    return points, vectors, labels


def simplex_boundary(radius: float) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * math.pi, 241)
    return np.array([vf.BARYCENTER + radius * (math.cos(t) * vf.U + math.sin(t) * vf.V) for t in theta])


def draw_plot(
    points: np.ndarray,
    vectors: np.ndarray,
    labels: np.ndarray | None,
    *,
    output: Path,
    radius: float,
    vector_scale: float,
    point_size: float,
    dpi: int,
) -> None:
    fig = plt.figure(figsize=(9.5, 8.0), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")

    simplex = Poly3DCollection([vf.VERTICES], alpha=0.16, facecolor="#8ecae6", edgecolor="black", linewidth=1.3)
    ax.add_collection3d(simplex)
    closed_vertices = np.vstack([vf.VERTICES, vf.VERTICES[0]])
    ax.plot(closed_vertices[:, 0], closed_vertices[:, 1], closed_vertices[:, 2], color="black", linewidth=1.6)

    boundary = simplex_boundary(radius)
    ax.plot(
        boundary[:, 0],
        boundary[:, 1],
        boundary[:, 2],
        color="#d00000",
        linestyle="--",
        linewidth=1.5,
        alpha=0.8,
    )

    if labels is None:
        point_colors = "#3a3a3a"
    else:
        point_colors = BASIN_COLORS[labels % len(BASIN_COLORS)]

    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=point_colors,
        s=point_size,
        depthshade=False,
        alpha=0.72,
    )

    magnitudes = np.linalg.norm(vectors, axis=1)
    vector_colors = plt.cm.viridis(magnitudes / max(float(magnitudes.max()), 1.0e-12))
    ax.quiver(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        vectors[:, 0],
        vectors[:, 1],
        vectors[:, 2],
        length=vector_scale,
        normalize=False,
        colors=vector_colors,
        arrow_length_ratio=0.22,
        linewidth=0.55,
        alpha=0.65,
    )

    for index, vertex in enumerate(vf.VERTICES):
        label_direction = vertex - vf.BARYCENTER
        label_position = vertex + 0.08 * label_direction / np.linalg.norm(label_direction)
        ax.text(
            label_position[0],
            label_position[1],
            label_position[2],
            f"p{index + 1}={vf.POSTERIOR[index]:.2f}",
            fontsize=11,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        )

    if labels is not None:
        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=BASIN_COLORS[index],
                markersize=6,
                label=f"nearest vertex {index + 1}",
            )
            for index in range(vf.K)
        ]
        ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.9)

    vf.equal_axis_3d(ax, np.vstack([points, boundary, vf.VERTICES]))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=23.0, azim=-52.0)
    ax.grid(False)
    ax.set_title(f"Training initial points and vector field, N={len(points)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    points, vectors, labels = load_training_data(args.dataset)
    draw_plot(
        points,
        vectors,
        labels,
        output=args.output,
        radius=args.radius,
        vector_scale=args.vector_scale,
        point_size=args.point_size,
        dpi=args.dpi,
    )
    print(f"Wrote {args.output} with all {len(points)} training initial point(s) from {args.dataset}.")


if __name__ == "__main__":
    main()
