#!/usr/bin/env python3
"""Plot integral curves of dX/dt = F0(X) for disk points in the simplex plane."""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import vector_field as vf


BASIN_COLORS = np.array(["#d55e00", "#0072b2", "#009e73"])


@dataclass(frozen=True)
class TrajectoryTask:
    """A set of initial-point angular sectors owned by one worker."""

    theta_indices: np.ndarray
    nr: int
    ntheta: int
    radius: float
    t_end: float
    steps: int
    quadrature_order: int


def rk4_step(point: np.ndarray, dt: float, nodes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Advance one Runge-Kutta step for dX/dt = F0(X)."""

    k1 = vf.mean_velocity(point, nodes, weights)
    k2 = vf.mean_velocity(point + 0.5 * dt * k1, nodes, weights)
    k3 = vf.mean_velocity(point + 0.5 * dt * k2, nodes, weights)
    k4 = vf.mean_velocity(point + dt * k3, nodes, weights)
    return point + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_trajectory(
    initial_point: np.ndarray,
    *,
    t_end: float,
    steps: int,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Integrate one trajectory from time 0 to t_end."""

    dt = t_end / float(steps)
    trajectory = np.empty((steps + 1, vf.K), dtype=float)
    trajectory[0] = initial_point

    point = initial_point.copy()
    for step in range(1, steps + 1):
        point = rk4_step(point, dt, nodes, weights)
        trajectory[step] = point

    return trajectory


def nearest_vertex_labels(points: np.ndarray) -> np.ndarray:
    """Classify endpoints by nearest simplex vertex."""

    distances = np.linalg.norm(points[:, None, :] - vf.VERTICES[None, :, :], axis=2)
    return np.argmin(distances, axis=1)


def compute_sector_trajectories(task: TrajectoryTask) -> tuple[np.ndarray, np.ndarray]:
    """Compute integral curves for one angular sector of initial points."""

    nodes, weights = vf.quadrature_nodes(task.quadrature_order)
    initial_points = vf.simplex_circle_points_for_thetas(
        task.theta_indices,
        nr=task.nr,
        ntheta=task.ntheta,
        radius=task.radius,
    )
    trajectories = np.stack(
        [
            integrate_trajectory(
                point,
                t_end=task.t_end,
                steps=task.steps,
                nodes=nodes,
                weights=weights,
            )
            for point in initial_points
        ]
    )
    labels = nearest_vertex_labels(trajectories[:, -1, :])
    return trajectories, labels


def compute_trajectories(
    *,
    nr: int,
    ntheta: int,
    radius: float,
    workers: int,
    t_end: float,
    steps: int,
    quadrature_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute trajectories for the same disk grid used by vector_field.py."""

    theta_chunks = vf.split_theta_indices(ntheta, workers)
    tasks = [
        TrajectoryTask(
            theta_indices=chunk,
            nr=nr,
            ntheta=ntheta,
            radius=radius,
            t_end=t_end,
            steps=steps,
            quadrature_order=quadrature_order,
        )
        for chunk in theta_chunks
    ]

    if len(tasks) == 1:
        results = [compute_sector_trajectories(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
            results = list(executor.map(compute_sector_trajectories, tasks))

    trajectories = np.vstack([result[0] for result in results])
    labels = np.concatenate([result[1] for result in results])
    return trajectories, labels


def simplex_boundary(radius: float) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * math.pi, 241)
    return np.array([vf.BARYCENTER + radius * (math.cos(t) * vf.U + math.sin(t) * vf.V) for t in theta])


def draw_simplex(ax: plt.Axes, *, radius: float) -> np.ndarray:
    """Draw the simplex triangle, its boundary, labels, and the disk boundary."""

    simplex = Poly3DCollection([vf.VERTICES], alpha=0.18, facecolor="#8ecae6", edgecolor="black", linewidth=1.3)
    ax.add_collection3d(simplex)

    closed_vertices = np.vstack([vf.VERTICES, vf.VERTICES[0]])
    ax.plot(closed_vertices[:, 0], closed_vertices[:, 1], closed_vertices[:, 2], color="black", linewidth=1.6)

    boundary = simplex_boundary(radius)
    ax.plot(boundary[:, 0], boundary[:, 1], boundary[:, 2], color="#d00000", linewidth=1.7)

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

    return boundary


def draw_plot(
    trajectories: np.ndarray,
    labels: np.ndarray,
    *,
    output: Path,
    radius: float,
    dpi: int,
    alpha: float,
    linewidth: float,
    t_end: float,
    steps: int,
) -> None:
    """Draw the integral curves and basin labels."""

    fig = plt.figure(figsize=(9.5, 8.0), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    boundary = draw_simplex(ax, radius=radius)

    for trajectory, label in zip(trajectories, labels):
        color = BASIN_COLORS[int(label)]
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            trajectory[:, 2],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
        )

    endpoints = trajectories[:, -1, :]
    ax.scatter(
        endpoints[:, 0],
        endpoints[:, 1],
        endpoints[:, 2],
        c=BASIN_COLORS[labels],
        s=7,
        depthshade=False,
        alpha=0.75,
    )

    handles = [
        Line2D([0], [0], color=BASIN_COLORS[index], lw=2.0, label=f"ends nearest p{index + 1}")
        for index in range(vf.K)
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.9)

    all_points = np.vstack([trajectories.reshape(-1, vf.K), boundary, vf.VERTICES])
    vf.equal_axis_3d(ax, all_points)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=23.0, azim=-52.0)
    ax.grid(False)
    ax.set_title(f"Integral curves of F0, t=0 to {t_end:g} in {steps} steps")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    default_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    parser = argparse.ArgumentParser(description="Plot basin-style integral curves for dX/dt = F0(X).")
    parser.add_argument("--nr", type=vf.positive_int, default=8, help="number of radial intervals")
    parser.add_argument("--ntheta", type=vf.positive_int, default=32, help="number of angular sectors")
    parser.add_argument("--radius", type=positive_float, default=math.sqrt(vf.VARIANCE), help="disk radius")
    parser.add_argument("--workers", type=vf.positive_int, default=64, help="parallel CPU workers")
    parser.add_argument("--quadrature-order", type=vf.positive_int, default=128, help="Gauss-Legendre quadrature order")
    parser.add_argument("--t-end", type=positive_float, default=8.0, help="final integration time")
    parser.add_argument("--steps", type=vf.positive_int, default=40, help="number of integration time steps")
    parser.add_argument("--alpha", type=positive_float, default=0.46, help="trajectory line opacity")
    parser.add_argument("--linewidth", type=positive_float, default=0.85, help="trajectory line width")
    parser.add_argument("--dpi", type=vf.positive_int, default=220, help="output PNG resolution")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output_plots") / "basin_attraction.png",
        help="output plot path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trajectories, labels = compute_trajectories(
        nr=args.nr,
        ntheta=args.ntheta,
        radius=args.radius,
        workers=args.workers,
        t_end=args.t_end,
        steps=args.steps,
        quadrature_order=args.quadrature_order,
    )
    draw_plot(
        trajectories,
        labels,
        output=args.output,
        radius=args.radius,
        dpi=args.dpi,
        alpha=args.alpha,
        linewidth=args.linewidth,
        t_end=args.t_end,
        steps=args.steps,
    )

    counts = np.bincount(labels, minlength=vf.K)
    count_text = ", ".join(f"p{index + 1}: {count}" for index, count in enumerate(counts))
    print(
        f"Wrote {args.output} with {len(trajectories)} trajectories "
        f"using {min(args.workers, args.ntheta)} worker region(s). Endpoint counts: {count_text}."
    )


if __name__ == "__main__":
    main()
